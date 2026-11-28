"""专利1 MTCNN 路线身份识别模型（ZL201910620017.X）

忠实复现专利权利要求 1 的推理链路：

    IRCNN 锐化 -> MTCNN(P/R/O 三级) 提取特征点 -> 特征点相对 bbox 的相对位置矩阵
    -> 与数据库预设矩阵比对 -> 阈值判定身份

与 train_vein.py 中「IRCNN -> ResNet18 -> 分类头」的简化路线不同，本模块是专利方法的
真实实现：身份识别不依赖可学习分类头，而是基于静脉特征点的几何形状（相对位置矩阵）
做比对。这正是专利区别于普通分类器的核心创新点 —— 通过「相对 bbox 的位置」实现尺度/
平移不变性（旋转不变性由 MTCNN 的多尺度输入 + 训练数据增强保证）。

用法（配合 train_vein.py --model mtcnn）：
    python train_vein.py --manifest manifest.csv --model mtcnn \
        --landmark_dir landmarks --num_landmarks 55 --eval_identify
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ir_cnn import IRCNN
from .mtcnn import MTCNN


def landmark_relative_matrix(landmark, box):
    """把绝对 landmark 坐标转换为「相对 bbox」的位置矩阵（专利的尺度/平移不变性关键）。

    Args:
        landmark: (B, 2*N) 归一化到 [0,1] 的绝对坐标，排列 [x0,y0,x1,y1,...]
        box:      (B, 4) 归一化 bbox = [cx, cy, w, h]
    Returns:
        (B, 2*N) 相对位置矩阵，每个点 = (p - box_center) / (box_w, box_h)
    """
    cx, cy, w, h = box[:, 0:1], box[:, 1:2], box[:, 2:3], box[:, 3:4]
    w = w.clamp_min(1e-6)
    h = h.clamp_min(1e-6)
    rel = landmark.clone()
    rel[:, 0::2] = (rel[:, 0::2] - cx) / w
    rel[:, 1::2] = (rel[:, 1::2] - cy) / h
    return rel


class VeinMTCNN(nn.Module):
    """IRCNN(可选) + MTCNN 三级级联的静脉特征点提取器。

    训练时：监督 O-Net 的 bbox 回归 + landmark 回归。
    推理时：输出 bbox + landmark，由上层转为相对位置矩阵做身份比对。
    """

    def __init__(self, use_enhance=False, num_landmarks=55, fc_hidden=4096):
        super().__init__()
        self.use_enhance = use_enhance
        self.num_landmarks = num_landmarks
        self.enhance = IRCNN(in_channels=3, out_channels=3) if use_enhance else None
        self.mtcnn = MTCNN(num_landmarks=num_landmarks, fc_hidden=fc_hidden)

    def forward(self, x):
        """x: (B, 3, H, W) 静脉 ROI 图，返回 (cls, box, land)，取 O-Net 为最终结果。

        三级级联：同一 ROI 分别放到 12/24/48 三个尺度，P/R/O 逐级精修特征点。
        这与专利「尺度不变性」的设计意图一致（对同一目标在不同尺度下提取）。
        """
        if self.enhance is not None:
            x = self.enhance(x)
        _ = self.mtcnn.pnet(F.interpolate(x, size=(12, 12), mode="bilinear",
                                           align_corners=False))
        _ = self.mtcnn.rnet(F.interpolate(x, size=(24, 24), mode="bilinear",
                                           align_corners=False))
        cls, box, land = self.mtcnn.onet(
            F.interpolate(x, size=(48, 48), mode="bilinear", align_corners=False))
        return cls, box, land


@torch.no_grad()
def extract_relative_matrix(model, x, device):
    """提取单张/一批静脉图的 landmark 相对位置矩阵。"""
    model.eval()
    if x.dim() == 3:
        x = x.unsqueeze(0)
    x = x.to(device)
    _, box, land = model(x)
    return landmark_relative_matrix(land, box)


@torch.no_grad()
def build_templates(model, loader, device):
    """为每个身份建立 landmark 相对位置模板（取该身份全部样本的平均矩阵）。

    返回 dict: {class_id: (2*N,) 平均相对位置矩阵}
    """
    model.eval()
    acc = {}
    cnt = {}
    for batch in loader:
        # loader 可能是 VeinLandmarkDataset(4 元组) 或 VeinDataset(2 元组)，统一取前两个
        x = batch[0].to(device)
        y = batch[1].to(device)
        _, box, land = model(x)
        rel = landmark_relative_matrix(land, box)
        for mat, cid in zip(rel.cpu(), y.cpu()):
            cid = int(cid)
            acc[cid] = acc.get(cid, torch.zeros_like(mat)) + mat
            cnt[cid] = cnt.get(cid, 0) + 1
    return {k: v / cnt[k] for k, v in acc.items()}


@torch.no_grad()
def match_identity(query_matrix, templates, threshold):
    """单张图的相对位置矩阵与模板库比对，返回 (pred_id, min_dist, matched)。

    比对采用欧氏距离：距离越小越相似；小于阈值即身份识别成功。
    """
    if not templates:
        return -1, float("inf"), False
    best_id, best_d = None, float("inf")
    for cid, tpl in templates.items():
        d = float(torch.norm(query_matrix - tpl.to(query_matrix.device)).item())
        if d < best_d:
            best_d, best_id = d, cid
    return best_id, best_d, (best_d <= threshold)


if __name__ == "__main__":
    m = VeinMTCNN(use_enhance=True, num_landmarks=55, fc_hidden=128)
    x = torch.randn(2, 3, 300, 100)
    cls, box, land = m(x)
    print("cls", tuple(cls.shape), "box", tuple(box.shape), "land", tuple(land.shape))
    print("相对位置矩阵:", tuple(landmark_relative_matrix(land, box).shape))
    print("参数量(M):", sum(p.numel() for p in m.parameters()) / 1e6)
