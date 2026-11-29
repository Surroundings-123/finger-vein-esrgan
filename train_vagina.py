"""阴道管协同分割训练脚本（专利 ZL202411915390.5 复现，降级版）

流程：多帧管状序列 -> 共享 U-Net 编码器逐帧特征提取 -> LSTM 时序建模
      -> U-Net 解码器分割参考帧病灶。

- 损失：Dice + 交叉熵 组合
- 支持训练/验证、最佳 Dice 保存

用法：
    # 1) 生成合成管状序列 + manifest
    python data_prepare_vagina.py --root ./vagina_syn --make_synthetic --out_csv vagina_manifest.csv
    # 2) 训练
    python train_vagina.py --manifest vagina_manifest.csv --epochs 30
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_prepare_vagina import VaginaDataset, load_samples
from models.vagina_seg import VaginaTubeSegNet
from models.checkpoint import save_checkpoint


def dice_loss(logits, mask, eps=1e-6):
    """二分类 Dice 损失。"""
    probs = torch.sigmoid(logits)
    mask = mask.float()
    inter = (probs * mask).sum()
    union = probs.sum() + mask.sum()
    return 1 - (2 * inter + eps) / (union + eps)


def dice_score(logits, mask, eps=1e-6):
    """二分类 Dice 系数。"""
    pred = (torch.sigmoid(logits) > 0.5).float()
    mask = mask.float()
    inter = (pred * mask).sum()
    return (2 * inter + eps) / (pred.sum() + mask.sum() + eps)


def _step(model, batch, device):
    frames, mask = [b.to(device) for b in batch]
    logits = model(frames)
    loss = F.binary_cross_entropy_with_logits(logits, mask.float()) + dice_loss(logits, mask)
    return loss, logits, mask


def train_one_epoch(model, loader, opt, device):
    model.train()
    loss_sum = dice_sum = n = 0
    for batch in loader:
        opt.zero_grad()
        loss, logits, mask = _step(model, batch, device)
        loss.backward()
        opt.step()
        n += mask.size(0)
        loss_sum += loss.item() * mask.size(0)
        dice_sum += dice_score(logits, mask).item() * mask.size(0)
    return loss_sum / n, dice_sum / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum = dice_sum = n = 0
    for batch in loader:
        loss, logits, mask = _step(model, batch, device)
        n += mask.size(0)
        loss_sum += loss.item() * mask.size(0)
        dice_sum += dice_score(logits, mask).item() * mask.size(0)
    return loss_sum / n, dice_sum / n


def split_samples(samples, val_ratio=0.25, seed=42):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(samples))
    rng.shuffle(idx)
    n_val = max(1, int(len(samples) * val_ratio))
    return ([samples[i] for i in idx[n_val:]],
            [samples[i] for i in idx[:n_val]])


def main():
    ap = argparse.ArgumentParser(description="阴道管协同分割训练（降级版）")
    ap.add_argument("--manifest", required=True, help="data_prepare_vagina.py 生成的 manifest.csv")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_ratio", type=float, default=0.25)
    ap.add_argument("--T", type=int, default=4, help="时序帧数")
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--lstm_hidden", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_dir", default="checkpoints_vagina")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备:", device)

    samples = load_samples(args.manifest)
    train_samples, val_samples = split_samples(samples, args.val_ratio, args.seed)
    print(f"样本: train {len(train_samples)} / val {len(val_samples)}")

    train_loader = DataLoader(VaginaDataset(train_samples, T=args.T),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(VaginaDataset(val_samples, T=args.T),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    model = VaginaTubeSegNet(T=args.T, base=args.base,
                             lstm_hidden=args.lstm_hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.out_dir, exist_ok=True)
    best_dice = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_dice = train_one_epoch(model, train_loader, opt, device)
        va_loss, va_dice = evaluate(model, val_loader, device)
        print(f"[Epoch {epoch:03d}] train loss {tr_loss:.4f} dice {tr_dice:.4f} | "
              f"val loss {va_loss:.4f} dice {va_dice:.4f}")
        if va_dice > best_dice:
            best_dice = va_dice
            save_checkpoint(os.path.join(args.out_dir, "best.pth"), model,
                            {"T": args.T, "base": args.base, "num_classes": 1,
                             "lstm_hidden": args.lstm_hidden})
    save_checkpoint(os.path.join(args.out_dir, "final.pth"), model,
                    {"T": args.T, "base": args.base, "num_classes": 1,
                     "lstm_hidden": args.lstm_hidden})
    print(f"训练完成，最佳验证 Dice {best_dice:.4f}，权重保存在 {args.out_dir}/best.pth")


if __name__ == "__main__":
    main()
