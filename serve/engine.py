"""推理引擎：统一加载 checkpoint + 预测，供 FastAPI 服务与本地演示复用。

每个引擎提供 from_checkpoint() 工厂方法（自包含权重重建），以及 predict() 方法
（接受 numpy 输入，返回 dict/numpy 结果）。模型均以 eval 模式运行，无梯度。
"""
import numpy as np
import torch

from models import EyeOcclusionNet, NPCNet, VaginaTubeSegNet
from models.checkpoint import load_checkpoint


def _device(device=None):
    return torch.device(device) if device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EyeEngine:
    """眼部遮挡检测推理：输入 RGB 人脸图，输出遮挡类别 + 双眼坐标 + 注意力图。"""

    def __init__(self, model, device):
        self.model = model.to(device).eval()
        self.device = device

    @classmethod
    def from_checkpoint(cls, ckpt_path, device=None):
        dev = _device(device)
        state, cfg = load_checkpoint(ckpt_path, dev)
        model = EyeOcclusionNet(num_classes=cfg.get("num_classes", 2))
        model.load_state_dict(state)
        return cls(model, dev)

    @torch.no_grad()
    def predict(self, img_rgb):
        """img_rgb: np.uint8 (H, W, 3) RGB -> 结果 dict。"""
        x = torch.from_numpy(img_rgb.astype(np.float32) / 255.0) \
                 .permute(2, 0, 1).unsqueeze(0).to(self.device)
        attn, kp, logits = self.model(x)
        prob = torch.softmax(logits, dim=1)[0]
        label = int(prob.argmax())
        return {
            "label": label,
            "occluded": bool(label == 1),
            "confidence": float(prob.max()),
            "keypoints": [round(v, 4) for v in kp[0].cpu().numpy().tolist()],
            "attention_map": attn[0, 0].cpu().numpy(),
        }


class NPCEngine:
    """鼻咽癌多模态分割推理：输入 (3,D,H,W) 体积，输出分割 mask。"""

    def __init__(self, model, device):
        self.model = model.to(device).eval()
        self.device = device

    @classmethod
    def from_checkpoint(cls, ckpt_path, device=None):
        dev = _device(device)
        state, cfg = load_checkpoint(ckpt_path, dev)
        model = NPCNet(base=cfg.get("base", 16), num_classes=cfg.get("num_classes", 2),
                       n_nodes=cfg.get("n_nodes", 64))
        model.load_state_dict(state)
        return cls(model, dev)

    @torch.no_grad()
    def predict(self, vol):
        """vol: np.float32 (3, D, H, W) -> mask: np.int64 (D, H, W)。

        与训练一致的归一化：按全体积 min/max 缩放到 [0,1]。
        """
        vol = vol.astype(np.float32)
        vmin, vmax = vol.min(), vol.max()
        vol = (vol - vmin) / max(vmax - vmin, 1e-6)
        x = torch.from_numpy(vol).unsqueeze(0).to(self.device)
        logits = self.model(x)
        return logits[0].argmax(0).cpu().numpy()


class VaginaEngine:
    """阴道管协同分割推理：输入 (T, H, W) 帧序列，输出参考帧病灶 mask。"""

    def __init__(self, model, device):
        self.model = model.to(device).eval()
        self.device = device

    @classmethod
    def from_checkpoint(cls, ckpt_path, device=None):
        dev = _device(device)
        state, cfg = load_checkpoint(ckpt_path, dev)
        model = VaginaTubeSegNet(T=cfg.get("T", 4), base=cfg.get("base", 16),
                                 num_classes=cfg.get("num_classes", 1),
                                 lstm_hidden=cfg.get("lstm_hidden", 64))
        model.load_state_dict(state)
        return cls(model, dev)

    @torch.no_grad()
    def predict(self, frames):
        """frames: np.float32 (T, H, W) -> mask: np.int64 (H, W)。

        与训练一致的归一化：(x - 30) / (200 - 30)。
        """
        frames = (frames.astype(np.float32) - 30.0) / (200.0 - 30.0)
        x = torch.from_numpy(frames) \
                 .unsqueeze(1).unsqueeze(0).to(self.device)  # (1,T,1,H,W)
        logits = self.model(x)
        return (torch.sigmoid(logits[0, 0]) > 0.5).long().cpu().numpy()


def build_engine(name, ckpt_path, device=None):
    """按名称构建对应引擎。name ∈ {eye, npc, vagina}。"""
    return {"eye": EyeEngine, "npc": NPCEngine, "vagina": VaginaEngine}[name] \
        .from_checkpoint(ckpt_path, device)
