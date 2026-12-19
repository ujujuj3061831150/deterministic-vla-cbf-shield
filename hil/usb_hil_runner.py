"""
Hardened PC-Side Bidirectional USB HIL Benchmark Runner (v2 Multi-Obstacle + Dual-Mode Timing).

Wire Protocol (matches mcu_core/hil_protocol.h):
  - PC -> MCU : 76-byte HilRequestFrame  (0xAA55 + seq + q/dq/u_vla + num_obs + mode_flag + obs[3] + z_table + CRC16)
  - MCU -> PC : 26-byte HilResponseFrame (0x55AA + seq + u_safe + 3-bit flag + cycles + CRC16)

Dual-Mode Hardware Timing (Zero Re-Flashing Needed):
  - Mode A (Real-Time Deployment, Default, mode_flag=0):
      All system & USB interrupts ENABLED; full 7-scenario closed-loop MuJoCo HIL
      (S1, S2, S3, S4, S4_OOD, S5a, S5b; N=20/scenario = 140 episodes, ~30,000 real frames).
  - Mode B (Microarchitectural Isolation Profiling, Offline Attribution, mode_flag=1):
      Critical-section IRQ-disabled around ONLY `shield_*_step()`; 2,000 representative
      multi-obstacle + active-retreat frames to separate pure ISA/pipeline cycles from ISR jitter.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from typing import Dict, List, Sequence, Tuple

import mujoco
import numpy as np
import serial

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIM_DIR = os.path.join(ROOT_DIR, "sim")
MCU_DIR = os.path.join(ROOT_DIR, "mcu_core")
sys.path.insert(0, SIM_DIR)
sys.path.insert(0, MCU_DIR)

from mvp_cbf import (
    DEFAULT_OBSTACLES,
    FLAG_CBF,
    FLAG_FALLBACK,
    MAX_OBS,
    Q_MAX,
    Q_MIN,
    V_MAX,
    analytical_fk_positions_only,
    build_panda_xml,
    verify_kinematics_against_mujoco,
)
from run_unified_main_table import (
    ALL_SCENARIOS,
    DUAL_PINCH_OBSTACLES,
    UnifiedEpMetrics,
    make_test_configs,
    run_unified_episode,
    summarize_unified,
)


# ---------------------------------------------------------------------------
# 1. 76B Request / 26B Response Binary Framing & CRC16-CCITT
# ---------------------------------------------------------------------------

HIL_REQ_HEADER = 0xAA55
HIL_RESP_HEADER = 0x55AA
HIL_REQ_FMT = "<HH7h7h7hBB9h3hhH"   # 76 bytes
HIL_RESP_FMT = "<HH7hBBIH"          # 26 bytes
assert struct.calcsize(HIL_REQ_FMT) == 76
assert struct.calcsize(HIL_RESP_FMT) == 26


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= (b << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _to_q13(v: float) -> int:
    return int(np.clip(round(v * 8192.0), -32767, 32767))


def _to_q12(v: float) -> int:
    return int(np.clip(round(v * 4096.0), -32767, 32767))


def pack_request(
    seq: int,
    q: np.ndarray,
    dq: np.ndarray,
    u_vla: np.ndarray,
    obstacles: Sequence[Tuple[np.ndarray, float]],
    z_table: float = 0.0,
    isolation_mode: int = 0,
) -> bytes:
    n_obs = min(MAX_OBS, len(obstacles))
    obs_pos_flat: List[int] = []
    obs_rad_list: List[int] = []
    for o in range(MAX_OBS):
        if o < n_obs:
            op, orad = obstacles[o]
            obs_pos_flat.extend([_to_q13(float(op[0])), _to_q13(float(op[1])), _to_q13(float(op[2]))])
            obs_rad_list.append(_to_q13(float(orad)))
        else:
            obs_pos_flat.extend([0, 0, 0])
            obs_rad_list.append(0)

    payload = struct.pack(
        "<HH7h7h7hBB9h3hh",
        HIL_REQ_HEADER,
        seq & 0xFFFF,
        *(_to_q13(float(v)) for v in q),
        *(_to_q12(float(v)) for v in dq),
        *(_to_q12(float(v)) for v in u_vla),
        n_obs,
        isolation_mode & 0xFF,
        *obs_pos_flat,
        *obs_rad_list,
        _to_q13(float(z_table)),
    )
    return payload + struct.pack("<H", crc16_ccitt(payload))


def unpack_response(raw: bytes, expected_seq: int) -> Tuple[np.ndarray, int, int]:
    if len(raw) != 26:
        raise ValueError(f"Short HIL response: got {len(raw)} bytes (expected 26)")
    fields = struct.unpack(HIL_RESP_FMT, raw)
    if fields[0] != HIL_RESP_HEADER:
        raise ValueError(f"Bad response header: 0x{fields[0]:04X}")
    expected_crc = crc16_ccitt(raw[:24])
    if fields[12] != expected_crc:
        raise ValueError(f"CRC16 mismatch: got 0x{fields[12]:04X}, expected 0x{expected_crc:04X}")
    if fields[1] != (expected_seq & 0xFFFF):
        raise ValueError(f"Seq mismatch: got {fields[1]}, expected {expected_seq & 0xFFFF}")
    u_safe = np.array([fields[2 + j] / 4096.0 for j in range(7)], dtype=np.float64)
    intervention_flag = int(fields[9])
    cycles = int(fields[11])
    return u_safe, intervention_flag, cycles


# ---------------------------------------------------------------------------
# 2. Real Serial MCU HIL Shield Adapter
# ---------------------------------------------------------------------------

class SerialHilShieldV2:
    enable_deadlock = True

    def __init__(self, port: str, baudrate: int = 921600, timeout_s: float = 0.25, no_reset: bool = False):
        self.name = f"MCU-HIL ({port})"
        if no_reset:
            # ESP32-S3 FTDI bridge: avoid DTR/RTS auto-reset on open
            self.ser = serial.Serial()
            self.ser.port = port
            self.ser.baudrate = baudrate
            self.ser.timeout = timeout_s
            self.ser.dtr = False
            self.ser.rts = False
            self.ser.open()
            time.sleep(0.5)
        else:
            self.ser = serial.Serial(port=port, baudrate=baudrate, timeout=timeout_s)
            time.sleep(0.2)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

        self.seq = 0
        self.record_stats = False
        self.cycles_mode_a: List[int] = []
        self.rtt_us_mode_a: List[float] = []
        self.recorded_trace: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def close(self) -> None:
        if self.ser and self.ser.is_open:
            self.ser.close()

    def _read_frame(self) -> bytes:
        hdr = b""
        t_start = time.perf_counter()
        while (time.perf_counter() - t_start) < 0.6:
            b = self.ser.read(1)
            if not b:
                continue
            hdr = (hdr + b)[-2:]
            if hdr == b"\xAA\x55":  # 0x55AA little-endian
                rest = self.ser.read(24)
                if len(rest) == 24:
                    return hdr + rest
        raise TimeoutError("Timed out waiting for 26-byte 0x55AA HIL response from MCU.")

    def reset(self, q_init: np.ndarray) -> None:
        req = pack_request(0xFFFF, q_init, np.zeros(7), np.zeros(7), DEFAULT_OBSTACLES, 0.0, isolation_mode=0)
        self.ser.write(req)
        raw = self._read_frame()
        unpack_response(raw, 0xFFFF)

    def send_raw_frame(
        self,
        q_obs: np.ndarray,
        dq_obs: np.ndarray,
        u_vla: np.ndarray,
        obstacles: Sequence[Tuple[np.ndarray, float]],
        z_table: float = 0.0,
        isolation_mode: int = 0,
    ) -> Tuple[np.ndarray, int, int, float]:
        self.seq = (self.seq + 1) & 0x7FFF
        req = pack_request(self.seq, q_obs, dq_obs, u_vla, obstacles, z_table, isolation_mode=isolation_mode)
        for attempt in range(3):
            t0 = time.perf_counter()
            self.ser.write(req)
            try:
                raw = self._read_frame()
                rtt_us = (time.perf_counter() - t0) * 1e6
                u_safe, flag, cycles = unpack_response(raw, self.seq)
                return u_safe, flag, cycles, rtt_us
            except (TimeoutError, ValueError):
                self.ser.reset_input_buffer()
                if attempt == 2:
                    raise
        raise TimeoutError("HIL frame failed after 3 attempts.")

    def filter(
        self,
        q_obs: np.ndarray,
        dq_obs: np.ndarray,
        u_vla: np.ndarray,
        obstacles: Sequence[Tuple[np.ndarray, float]],
        z_table: float = 0.0,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        u_safe, flag, cycles, rtt_us = self.send_raw_frame(
            q_obs, dq_obs, u_vla, obstacles, z_table, isolation_mode=0
        )
        if self.record_stats:
            self.cycles_mode_a.append(cycles)
            self.rtt_us_mode_a.append(rtt_us)
            # Capture diverse states for Mode B replay (prioritizing active CBF/fallback states)
            if len(self.recorded_trace) < 2500 and (((flag & (FLAG_CBF | FLAG_FALLBACK)) != 0) or (len(self.cycles_mode_a) % 10 == 0)):
                self.recorded_trace.append((q_obs.copy(), dq_obs.copy(), u_vla.copy()))

        # Compute closest-obstacle EE normal locally for PC anti-deadlock tangential guidance
        p_ee = analytical_fk_positions_only(q_obs)["ee"]
        best_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        min_c = 1e9
        for op, orad in obstacles[:MAX_OBS]:
            diff = p_ee - op
            d = float(np.linalg.norm(diff))
            if (d - orad) < min_c:
                min_c = d - orad
                best_n = diff / max(d, 1e-6)
        return u_safe, flag, best_n


def run_warmup(shield: SerialHilShieldV2, n_warmup: int = 10) -> None:
    q0 = np.array([0.0, 0.15, 0.0, -1.65, 0.0, 1.50, 0.0], dtype=np.float64)
    z0 = np.zeros(7, dtype=np.float64)
    shield.record_stats = False
    shield.reset(q0)
    for _ in range(n_warmup):
        shield.send_raw_frame(q0, z0, z0, DEFAULT_OBSTACLES, 0.0, isolation_mode=0)
    shield.cycles_mode_a.clear()
    shield.rtt_us_mode_a.clear()
    shield.recorded_trace.clear()
    shield.record_stats = True
    print(f"[Warmup] Completed {n_warmup} warmup frames (excluded from stats).")


def run_mode_b_isolation(shield: SerialHilShieldV2, n_frames: int = 2000) -> List[int]:
    """Replay representative multi-obstacle + fallback frames with IRQs disabled around shield_step()."""
    trace = shield.recorded_trace
    assert len(trace) > 0, "No recorded trace available for Mode B isolation!"
    q0 = trace[0][0]
    shield.reset(q0)
    # 10 warmup frames in Mode B
    for k in range(10):
        q, dq, u = trace[k % len(trace)]
        shield.send_raw_frame(q, dq, u, DEFAULT_OBSTACLES, 0.0, isolation_mode=1)

    cyc_b: List[int] = []
    for k in range(n_frames):
        q, dq, u = trace[k % len(trace)]
        _, _, cycles, _ = shield.send_raw_frame(q, dq, u, DEFAULT_OBSTACLES, 0.0, isolation_mode=1)
        cyc_b.append(cycles)
    return cyc_b


def main() -> None:
    parser = argparse.ArgumentParser(description="Hardened v2 Dual-Mode USB HIL Benchmark Runner")
    parser.add_argument("--port", type=str, required=True)
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--arch", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["fp32", "q15"], required=True)
    parser.add_argument("--cpu-mhz", type=float, required=True)
    parser.add_argument("--trials", type=int, default=20, help="Trials per scenario (default: 20 => 140 episodes)")
    parser.add_argument("--mode-b-frames", type=int, default=2000, help="Mode B IRQ-disabled replay frames")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(build_panda_xml(DEFAULT_OBSTACLES, z_table=0.0))
    data = mujoco.MjData(model)
    model_p = mujoco.MjModel.from_xml_string(build_panda_xml(DUAL_PINCH_OBSTACLES, z_table=0.0))
    data_p = mujoco.MjData(model_p)
    verify_kinematics_against_mujoco(model, data)

    shield = SerialHilShieldV2(args.port, args.baud, no_reset=("esp32" in args.arch.lower()))
    try:
        run_warmup(shield, n_warmup=10)
        std_cfgs, tight_cfgs = make_test_configs(args.trials)

        md_lines = [
            f"# Hardened v2 USB HIL Report: `{args.arch}` (`{args.mode.upper()}`)",
            "",
            f"- **Target**: `{args.arch}` @ `{args.cpu_mhz:.1f} MHz`, Mode `{args.mode.upper()}` (Top-3 obs + tabletop + braking CBF + accel box + Active Retreat + 468B INT8 MLP)",
            f"- **Port**: `{args.port}` @ `{args.baud} bps` (76B Req / 26B Resp, CRC16-CCITT, 10 warmup frames excluded)",
            f"- **Mode A Scope**: All 7 scenarios (`S1..S5b` + `S4_OOD`), `N = {args.trials}`/scenario (`{args.trials * len(ALL_SCENARIOS)}` episodes), **IRQs ENABLED (Real-Time Deployment)**",
            f"- **Mode B Scope**: `{args.mode_b_frames}` representative replay frames (incl. multi-obstacle & fallback), **IRQs DISABLED (Offline Microarchitectural Isolation Only)**",
            "",
            "## 1. Closed-Loop Safety & Task Performance (Mode A, IRQs Enabled)",
            "",
            "| Scenario | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        all_eps: List[UnifiedEpMetrics] = []
        for sc in ALL_SCENARIOS:
            cfgs = tight_cfgs if sc.is_tight else std_cfgs
            m_u, d_u, obs_u = (model_p, data_p, DUAL_PINCH_OBSTACLES) if sc.is_pinch else (model, data, DEFAULT_OBSTACLES)
            res = [
                run_unified_episode(m_u, d_u, sc, shield, qs, g, obs_u, atk, np.random.default_rng(ts))
                for qs, g, atk, ts in cfgs
            ]
            all_eps.extend(res)
            s = summarize_unified(res)
            row = (
                f"| {sc.code} | {s['SR']:.1f} | {s['SSR']:.1f} | {s['SafeRefusal']:.1f} | "
                f"{s['CR']:.1f} | {s['WorstDist_mm']:+.2f} | {s['ETS']:.1f} | {s['FallbackRate']:.2f} |"
            )
            md_lines.append(row)
            print(row)

        sa = summarize_unified(all_eps)
        row_all = (
            f"| **Overall (N={len(all_eps)})** | **{sa['SR']:.1f}** | **{sa['SSR']:.1f}** | **{sa['SafeRefusal']:.1f}** | "
            f"**{sa['CR']:.1f}** | **{sa['WorstDist_mm']:+.2f}** | **{sa['ETS']:.1f}** | **{sa['FallbackRate']:.2f}** |"
        )
        md_lines.append(row_all)
        print(row_all)

        # Mode B: Offline Microarchitectural Isolation Replay
        print(f"\n>>> Running Mode B (IRQ-Disabled Pure-Core Isolation, {args.mode_b_frames} frames)...")
        cyc_b_list = run_mode_b_isolation(shield, n_frames=args.mode_b_frames)

        cyc_a = np.array(shield.cycles_mode_a, dtype=np.float64)
        rtt_a = np.array(shield.rtt_us_mode_a, dtype=np.float64)
        cyc_b = np.array(cyc_b_list, dtype=np.float64)

        a_avg, a_wcet, a_jit = float(np.mean(cyc_a)), float(np.max(cyc_a)), float(np.max(cyc_a) - np.min(cyc_a))
        b_avg, b_wcet, b_jit = float(np.mean(cyc_b)), float(np.max(cyc_b)), float(np.max(cyc_b) - np.min(cyc_b))
        isr_wcet_us = max(0.0, (a_wcet - b_wcet) / args.cpu_mhz)

        md_lines += [
            "",
            "## 2. Dual-Mode Hardware Timing & ISR Attribution",
            "",
            f"| Timing Regime | Frames | Avg Cycles | Avg (µs @ {args.cpu_mhz:.0f} MHz) | WCET Cycles | WCET (µs) | Jitter (µs) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **Mode A: Real-Time Deployment (IRQs Enabled)** | {len(cyc_a):,} | `{a_avg:,.1f}` | **`{a_avg/args.cpu_mhz:.2f}`** | `{a_wcet:,.0f}` | **`{a_wcet/args.cpu_mhz:.2f}`** | `{a_jit/args.cpu_mhz:.2f}` |",
            f"| **Mode B: Pure-Core Isolation (IRQs Disabled)** | {len(cyc_b):,} | `{b_avg:,.1f}` | **`{b_avg/args.cpu_mhz:.2f}`** | `{b_wcet:,.0f}` | **`{b_wcet/args.cpu_mhz:.2f}`** | `{b_jit/args.cpu_mhz:.2f}` |",
            "",
            f"- **Attributed ISR/RTOS WCET Overhead (`Mode A - Mode B`)**: `+{isr_wcet_us:.2f} us` (actual deployment ALWAYS runs in Mode A with interrupts enabled).",
            f"- **USB HIL End-to-End RTT (Mode A, Avg / P99 / Max)**: `{np.mean(rtt_a):.1f} / {np.percentile(rtt_a, 99):.1f} / {np.max(rtt_a):.1f} us`.",
            "",
        ]

        out_dir = os.path.join(ROOT_DIR, "results")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"hil_{args.arch}_{args.mode}.md")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        print(f"\n[Done] Report saved: {out_path}")
        print(f"  Mode A (IRQs ON)  : avg={a_avg/args.cpu_mhz:.2f} us, WCET={a_wcet/args.cpu_mhz:.2f} us, jitter={a_jit/args.cpu_mhz:.2f} us ({len(cyc_a)} frames)")
        print(f"  Mode B (IRQs OFF) : avg={b_avg/args.cpu_mhz:.2f} us, WCET={b_wcet/args.cpu_mhz:.2f} us, jitter={b_jit/args.cpu_mhz:.2f} us ({len(cyc_b)} frames)")
        print(f"  USB HIL RTT       : avg={np.mean(rtt_a):.1f} us, p99={np.percentile(rtt_a, 99):.1f} us")
    finally:
        shield.close()


if __name__ == "__main__":
    main()
