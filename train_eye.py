"""眼部遮挡检测训练脚本（专利 ZL201910343779.X / CN110084191B 复现）

专利三步流程：MTCNN 定位人脸/眼睛(S10) -> 注意力引导眼部定位(S11) -> 遮挡分类(S12)。
本脚本端到端训练 S11（注意力引导定位）+ S12（遮挡分类），多任务损失：

    total = CE(遮挡分类) + w_attn * MSE(注意力图, 高斯GT) + w_kp * MSE(眼部坐标, GT)

- 分类损失：CrossEntropyLoss（遮挡/未遮挡二分类）
- 注意力损失：与程序合成的高斯热力图做 MSE
- 定位损失：双眼中心坐标归一化回归 MSE
- 支持训练/验证、最佳权重保存、准确率/坐标误差评估

用法：
    # 1) 生成合成数据 + manifest
    python data_prepare_eye.py --root ./eye_syn --make_synthetic --out_csv eye_manifest.csv
    # 2) 训练（本地冒烟测试用少量 epoch）
    python train_eye.py --manifest eye_manifest.csv --epochs 20
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_prepare_eye import EyeOcclusionDataset, load_samples
from models.eye_occlusion import EyeOcclusionNet
from models.checkpoint import save_checkpoint


def split_samples(samples, val_ratio=0.2, seed=42):
    """随机划分 train/val。"""
    rng = np.random.RandomState(seed)
    idx = np.arange(len(samples))
    rng.shuffle(idx)
    n_val = max(1, int(len(samples) * val_ratio))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return ([samples[i] for i in train_idx],
            [samples[i] for i in val_idx])


def _step(model, batch, device, num_classes, w_attn, w_kp):
    x, y, eyes, heatmap = [b.to(device) for b in batch]
    attn, kp, logits = model(x)

    cls_loss = F.cross_entropy(logits, y)
    attn_loss = F.mse_loss(attn, heatmap)
    kp_loss = F.mse_loss(kp, eyes)
    loss = cls_loss + w_attn * attn_loss + w_kp * kp_loss
    return loss, logits, y, kp, eyes, attn_loss, kp_loss


def train_one_epoch(model, loader, opt, device, num_classes, w_attn, w_kp):
    model.train()
    total = correct = 0
    loss_sum = 0.0
    for batch in loader:
        opt.zero_grad()
        loss, logits, y, kp, eyes, _, _ = _step(model, batch, device,
                                                num_classes, w_attn, w_kp)
        loss.backward()
        opt.step()
        total += y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        loss_sum += loss.item() * y.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device, num_classes, w_attn, w_kp):
    model.eval()
    total = correct = 0
    loss_sum = 0.0
    kp_err_sum = 0.0
    for batch in loader:
        loss, logits, y, kp, eyes, _, _ = _step(model, batch, device,
                                                num_classes, w_attn, w_kp)
        total += y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        loss_sum += loss.item() * y.size(0)
        # 眼部坐标平均绝对误差（归一化坐标）
        kp_err_sum += (kp - eyes).abs().sum().item()
    return loss_sum / total, correct / total, kp_err_sum / (total * 4)


def main():
    ap = argparse.ArgumentParser(description="眼部遮挡检测训练")
    ap.add_argument("--manifest", required=True, help="data_prepare_eye.py 生成的 manifest.csv")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--num_classes", type=int, default=2, help="遮挡类别数（默认二分类）")
    ap.add_argument("--attn_weight", type=float, default=1.0, help="注意力图 MSE 权重")
    ap.add_argument("--kp_weight", type=float, default=10.0, help="眼部坐标 MSE 权重")
    ap.add_argument("--size", default="128,128", help="图像尺寸 (H,W)")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default=None, help="cuda / cpu，默认自动选择")
    ap.add_argument("--out_dir", default="checkpoints_eye", help="权重保存目录")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备:", device)

    samples = load_samples(args.manifest)
    train_samples, val_samples = split_samples(samples, args.val_ratio, args.seed)
    size = tuple(int(x) for x in args.size.split(","))
    print(f"样本: train {len(train_samples)} / val {len(val_samples)}, 尺寸 {size}")

    train_ds = EyeOcclusionDataset(train_samples, size=size)
    val_ds = EyeOcclusionDataset(val_samples, size=size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    model = EyeOcclusionNet(num_classes=args.num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.out_dir, exist_ok=True)
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt, device,
                                          args.num_classes, args.attn_weight,
                                          args.kp_weight)
        va_loss, va_acc, va_kp = evaluate(model, val_loader, device,
                                          args.num_classes, args.attn_weight,
                                          args.kp_weight)
        print(f"[Epoch {epoch:03d}] train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} kp_err {va_kp:.4f}")
        if va_acc > best_acc:
            best_acc = va_acc
            save_checkpoint(os.path.join(args.out_dir, "best.pth"), model,
                            {"num_classes": args.num_classes})
    save_checkpoint(os.path.join(args.out_dir, "final.pth"), model,
                    {"num_classes": args.num_classes})
    print(f"训练完成，最佳验证准确率 {best_acc:.4f}，权重保存在 {args.out_dir}/best.pth")


if __name__ == "__main__":
    main()
