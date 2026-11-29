"""推理服务（FastAPI）：把 3 个专利模型封装成 HTTP 接口，供眼镜项目调用。

端点：
  GET  /health           健康检查
  POST /infer/eye        上传人脸图 -> 遮挡类别 + 置信度 + 双眼坐标
  POST /infer/npc        上传 t1/t1c/t2 三个 .npy -> 肿瘤分割 mask
  POST /infer/vagina     上传 .npy (T,H,W) 帧序列 -> 病灶分割 mask

启动：
  uvicorn serve.app:app --host 0.0.0.0 --port 8000

权重路径可用环境变量覆盖：
  EYE_CKPT / NPC_CKPT / VAGINA_CKPT（默认 checkpoints_*/best.pth）
"""
import io
import os

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException

from serve.engine import EyeEngine, NPCEngine, VaginaEngine

app = FastAPI(title="术视智联 · 专利模型推理服务")

EYE_CKPT = os.environ.get("EYE_CKPT", "checkpoints_eye/best.pth")
NPC_CKPT = os.environ.get("NPC_CKPT", "checkpoints_npc/best.pth")
VAGINA_CKPT = os.environ.get("VAGINA_CKPT", "checkpoints_vagina/best.pth")

_engines = {}


def get_engine(name):
    if name not in _engines:
        cls, path = {
            "eye": (EyeEngine, EYE_CKPT),
            "npc": (NPCEngine, NPC_CKPT),
            "vagina": (VaginaEngine, VAGINA_CKPT),
        }[name]
        if not os.path.exists(path):
            raise HTTPException(500, f"权重不存在: {path}，请先训练对应模型")
        _engines[name] = cls.from_checkpoint(path)
    return _engines[name]


async def _read_npy(file: UploadFile) -> np.ndarray:
    data = await file.read()
    arr = np.load(io.BytesIO(data))
    return arr


@app.get("/health")
def health():
    return {"status": "ok", "models": ["eye", "npc", "vagina"]}


@app.post("/infer/eye")
async def infer_eye(file: UploadFile = File(...)):
    """输入 RGB 人脸图，返回遮挡检测结果。"""
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "无法解析图片")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = get_engine("eye").predict(img_rgb)
    result.pop("attention_map", None)  # 注意力图较大，接口只回结构化结果
    return result


@app.post("/infer/npc")
async def infer_npc(t1: UploadFile = File(...), t1c: UploadFile = File(...),
                    t2: UploadFile = File(...)):
    """上传三模态体积（各为 (D,H,W) 的 .npy），返回肿瘤分割 mask 前景像素数与体积。"""
    vols = [await _read_npy(f) for f in (t1, t1c, t2)]
    vol = np.stack(vols, axis=0).astype(np.float32)  # (3,D,H,W)
    mask = get_engine("npc").predict(vol)
    return {"shape": list(mask.shape), "foreground_voxels": int(mask.sum())}


@app.post("/infer/vagina")
async def infer_vagina(file: UploadFile = File(...)):
    """上传 (T,H,W) 帧序列 .npy，返回参考帧病灶 mask 前景像素数。"""
    frames = (await _read_npy(file)).astype(np.float32)
    mask = get_engine("vagina").predict(frames)
    return {"shape": list(mask.shape), "foreground_pixels": int(mask.sum())}
