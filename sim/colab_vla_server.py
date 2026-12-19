"""
Colab T4 OpenVLA-7B FastAPI Inference Server (Phase 2: 100% Pure OpenVLA Cloud-Edge-End HIL).
Loads openvla/openvla-7b-finetuned-libero-spatial in 4-bit NF4/FP16 with SDPA + KV cache (NO flash-attn).
Exposes:
  - GET  /health  -> {"status": "ok", "model": "...", "gpu": "..."}
  - POST /predict -> accepts {"image_b64": "<jpeg base64>", "instruction": "<text>", "unnorm_key": "libero_spatial"}
                     returns {"action": [dx, dy, dz, droll, dpitch, dyaw, gripper], "gpu_ms": float}
"""
from __future__ import annotations

import base64
import io
import time
from typing import List, Optional

import torch
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

MODEL_ID = "openvla/openvla-7b-finetuned-libero-spatial"
UNNORM_KEY_DEFAULT = "libero_spatial"

app = FastAPI(title="OpenVLA-7B LIBERO-Spatial Inference Server")

processor = None
vla = None


class PredictRequest(BaseModel):
    image_b64: str
    instruction: str
    unnorm_key: Optional[str] = UNNORM_KEY_DEFAULT


class PredictResponse(BaseModel):
    action: List[float]
    gpu_ms: float


def load_model() -> None:
    global processor, vla
    print(f"[OpenVLA] Loading processor & 4-bit model: {MODEL_ID} ...", flush=True)
    t0 = time.perf_counter()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        attn_implementation="sdpa",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    vla.eval()
    print(f"[OpenVLA] Model ready in {time.perf_counter() - t0:.1f}s on {torch.cuda.get_device_name(0)}", flush=True)


@app.on_event("startup")
def _startup() -> None:
    load_model()


@app.get("/health")
def health():
    return {
        "status": "ok" if vla is not None else "loading",
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    img_bytes = base64.b64decode(req.image_b64)
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    # Official OpenVLA LIBERO prompt format
    prompt = f"In: What action should the robot take to {req.instruction.lower()}?\nOut:"

    inputs = processor(prompt, image).to("cuda:0", dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        stats = getattr(vla, "norm_stats", {})
        ukey = (
            req.unnorm_key
            if (req.unnorm_key and req.unnorm_key in stats)
            else next(iter(stats.keys()), UNNORM_KEY_DEFAULT)
        )
        action = vla.predict_action(
            **inputs,
            unnorm_key=ukey,
            do_sample=False,
            use_cache=True,
        )
    torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t0) * 1000.0
    return PredictResponse(action=[float(x) for x in action], gpu_ms=gpu_ms)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
