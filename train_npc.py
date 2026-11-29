"""鼻咽癌多模态 MRI 分割训练脚本（专利 ZL202210817199.1 / CN115187613B 复现）

流程：共享 3D U-Net 编码器逐模态编码 -> 通道/空间注意力融合 -> GloRe 图卷积
      -> 3D U-Net 解码器 -> 分割。

- 损失：Dice + 交叉熵 组合（医学分割常用）
- 支持训练/验证、最佳 Dice 保存
- 权利要求 4：--pretrain_epochs > 0 时，先用单模态（T1C）训练共享编码器，
  再把编码器权重迁移到三模态完整网络继续训练

用法：
    # 1) 生成合成 3D 多模态体积 + manifest
    python data_prepare_npc.py --root ./npc_syn --make_synthetic --out_csv npc_manifest.csv
    # 2) 训练（本地冒烟测试用少量 epoch）
    python train_npc.py --manifest npc_manifest.csv --epochs 30
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_prepare_npc import NPCDataset, load_samples
from models.npc_seg import NPCNet
from models.checkpoint import save_checkpoint


def dice_loss(logits, mask, num_classes=2, eps=1e-6):
    """多类别 Dice 损失（对前景类别求平均）。"""
    mask = mask.long()
    probs = torch.softmax(logits, dim=1)
    loss = 0.0
    for c in range(1, num_classes):  # 忽略背景类 0
        p = probs[:, c]
        t = (mask == c).float()
        inter = (p * t).sum()
        union = p.sum() + t.sum()
        loss += 1 - (2 * inter + eps) / (union + eps)
    return loss / (num_classes - 1)


def dice_score(logits, mask, num_classes=2, eps=1e-6):
    """前景类别平均 Dice 系数（评估指标）。"""
    mask = mask.long()
    pred = logits.argmax(1)
    scores = []
    for c in range(1, num_classes):
        p = (pred == c).float()
        t = (mask == c).float()
        inter = (p * t).sum()
        scores.append((2 * inter + eps) / (p.sum() + t.sum() + eps))
    return sum(scores) / len(scores)


def _step(model, batch, device, num_classes):
    vol, mask = [b.to(device) for b in batch]
    logits = model(vol)
    loss = F.cross_entropy(logits, mask) + dice_loss(logits, mask, num_classes)
    return loss, logits, mask


def train_one_epoch(model, loader, opt, device, num_classes):
    model.train()
    loss_sum = dice_sum = n = 0
    for batch in loader:
        opt.zero_grad()
        loss, logits, mask = _step(model, batch, device, num_classes)
        loss.backward()
        opt.step()
        n += mask.size(0)
        loss_sum += loss.item() * mask.size(0)
        dice_sum += dice_score(logits, mask, num_classes).item() * mask.size(0)
    return loss_sum / n, dice_sum / n


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    loss_sum = dice_sum = n = 0
    for batch in loader:
        loss, logits, mask = _step(model, batch, device, num_classes)
        n += mask.size(0)
        loss_sum += loss.item() * mask.size(0)
        dice_sum += dice_score(logits, mask, num_classes).item() * mask.size(0)
    return loss_sum / n, dice_sum / n


def split_samples(samples, val_ratio=0.25, seed=42):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(samples))
    rng.shuffle(idx)
    n_val = max(1, int(len(samples) * val_ratio))
    return ([samples[i] for i in idx[n_val:]],
            [samples[i] for i in idx[:n_val]])


class SingleModalityDataset(torch.utils.data.Dataset):
    """权利要求 4 共享编码器预训练：只取单一模态（默认 T1C，索引 1）。"""

    def __init__(self, samples, modality=1):
        self.ds = NPCDataset(samples)
        self.m = modality

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        vol, mask = self.ds[idx]
        return vol[self.m:self.m + 1], mask  # (1, D, H, W)


def pretrain_encoder(args, train_samples, val_samples, device):
    """权利要求 4：选取单模态对共享编码器进行预训练，返回编码器权重。"""
    print(f"== 共享编码器单模态预训练（T1C，{args.pretrain_epochs} epoch）==")
    pre_model = NPCNet(base=args.base, num_classes=args.num_classes,
                       n_nodes=args.n_nodes, num_modalities=1).to(device)
    opt = torch.optim.Adam(pre_model.parameters(), lr=args.lr)
    train_loader = DataLoader(SingleModalityDataset(train_samples),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    for epoch in range(1, args.pretrain_epochs + 1):
        tr_loss, tr_dice = train_one_epoch(pre_model, train_loader, opt,
                                           device, args.num_classes)
        print(f"[预训练 Epoch {epoch:03d}] train loss {tr_loss:.4f} dice {tr_dice:.4f}")
    return pre_model.encoder.state_dict()


def main():
    ap = argparse.ArgumentParser(description="鼻咽癌 MRI 分割训练")
    ap.add_argument("--manifest", required=True, help="data_prepare_npc.py 生成的 manifest.csv")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_ratio", type=float, default=0.25)
    ap.add_argument("--base", type=int, default=16, help="编码器基础通道数")
    ap.add_argument("--num_classes", type=int, default=2)
    ap.add_argument("--n_nodes", type=int, default=64, help="GloRe 节点数")
    ap.add_argument("--pretrain_epochs", type=int, default=0,
                    help="权利要求4：单模态(T1C)共享编码器预训练 epoch 数（0=关闭）")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default=None, help="cuda / cpu")
    ap.add_argument("--out_dir", default="checkpoints_npc", help="权重保存目录")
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

    train_loader = DataLoader(NPCDataset(train_samples), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(NPCDataset(val_samples), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)

    model = NPCNet(base=args.base, num_classes=args.num_classes,
                   n_nodes=args.n_nodes).to(device)
    if args.pretrain_epochs > 0:
        enc_state = pretrain_encoder(args, train_samples, val_samples, device)
        model.encoder.load_state_dict(enc_state)
        print("单模态预训练编码器权重已迁移到三模态网络")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.out_dir, exist_ok=True)
    best_dice = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_dice = train_one_epoch(model, train_loader, opt, device, args.num_classes)
        va_loss, va_dice = evaluate(model, val_loader, device, args.num_classes)
        print(f"[Epoch {epoch:03d}] train loss {tr_loss:.4f} dice {tr_dice:.4f} | "
              f"val loss {va_loss:.4f} dice {va_dice:.4f}")
        if va_dice > best_dice:
            best_dice = va_dice
            save_checkpoint(os.path.join(args.out_dir, "best.pth"), model,
                            {"base": args.base, "num_classes": args.num_classes,
                             "n_nodes": args.n_nodes})
    save_checkpoint(os.path.join(args.out_dir, "final.pth"), model,
                    {"base": args.base, "num_classes": args.num_classes,
                     "n_nodes": args.n_nodes})
    print(f"训练完成，最佳验证 Dice {best_dice:.4f}，权重保存在 {args.out_dir}/best.pth")


if __name__ == "__main__":
    main()
