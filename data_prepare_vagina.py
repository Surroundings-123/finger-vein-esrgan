"""阴道管协同分割数据准备（专利 ZL202411915390.5 复现用，降级版）

================ 数据方案 ================
无公开阴道管影像，采用"程序合成管状结构 + 病灶 + 时序形变"做冒烟测试：

  1. 生成一条水平管状结构（管壁高亮、管腔暗、背景深），模拟管腔
  2. 在管腔内放置高亮病灶（模拟病变/狭窄）
  3. 生成 T 帧序列：管状结构做正弦蠕动形变，病灶随之微动（模拟时序动态）
  4. 以中间帧为参考帧标注病灶 mask（分割监督）

真实数据扩展：拿到真实内镜/超声管腔序列后，按帧堆叠为 (T,1,H,W) 即可复用。

用法：
    python data_prepare_vagina.py --root ./vagina_syn --make_synthetic --out_csv vagina_manifest.csv
"""
import argparse
import csv
import os

import numpy as np
import torch
from torch.utils.data import Dataset


def _tube_frame(H, W, y_center, radius, phase, rng):
    """生成单帧管状结构：返回 (img, 中心线 y 坐标数组)。

    img 背景 30 / 管腔 60 / 管壁 200。
    """
    img = np.full((H, W), 30, dtype=np.float32)
    xs = np.arange(W, dtype=np.float32)[None, :]
    ys = np.arange(H, dtype=np.float32)[:, None]
    center = y_center + 2.0 * np.sin(xs / W * 2 * np.pi + phase)  # (1,W) 中心线
    dist = ys - center                                          # (H,W)
    lumen = np.abs(dist) <= radius - 2
    wall = (np.abs(dist) > radius - 2) & (np.abs(dist) < radius)
    img[lumen] = 60.0
    img[wall] = 200.0
    return img, center[0]


def _add_lesion(img, center_line, cx, radius, rng):
    """在管腔中心线 (cx, center_line[cx]) 处放高亮病灶椭圆。"""
    H, W = img.shape
    ys, xs = np.ogrid[0:H, 0:W]
    cy = center_line[int(cx)]
    rx, ry = radius, max(2, radius * 0.7)
    m = (((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2) <= 1.0
    img[m] = 160.0
    return m.astype(np.float32)


def generate_synthetic_data(root, n_samples=60, size=(64, 64), T=4, seed=42):
    """生成合成管状序列，目录结构: root/case_%03d/frame_%d.npy + mask.npy"""
    rng = np.random.RandomState(seed)
    H, W = size
    os.makedirs(root, exist_ok=True)
    samples = []
    for i in range(n_samples):
        y_center = H / 2 + rng.uniform(-4, 4)
        radius = rng.uniform(6, 9)
        lesion_cx = rng.uniform(W * 0.3, W * 0.7)

        frames = []
        mask = None
        ref = T // 2
        for t in range(T):
            phase = 2 * np.pi * t / T + rng.uniform(-0.5, 0.5)
            img, center = _tube_frame(H, W, y_center, radius, phase, rng)
            lesion_mask = _add_lesion(img, center, lesion_cx, radius, rng)
            frames.append(img)
            if t == ref:
                mask = (lesion_mask > 0.5).astype(np.int64)

        case_dir = os.path.join(root, f"case_{i:03d}")
        os.makedirs(case_dir, exist_ok=True)
        for t in range(T):
            np.save(os.path.join(case_dir, f"frame_{t}.npy"), frames[t])
        np.save(os.path.join(case_dir, "mask.npy"), mask)
        samples.append({"case_dir": case_dir})
    print(f"已生成 {len(samples)} 个合成管状序列 -> {root}")
    return samples


def write_manifest(samples, out_csv):
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_dir"])
        w.writeheader()
        for s in samples:
            w.writerow(s)
    print(f"manifest 已写入: {out_csv}")


def load_samples(manifest):
    samples = []
    with open(manifest, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            samples.append({"case_dir": row["case_dir"]})
    return samples


class VaginaDataset(Dataset):
    """阴道管序列数据集。

    __getitem__ 返回 (frames, mask)：
        frames : (T, 1, H, W) float32，归一化到 [0,1]
        mask   : (1, H, W) int64，参考帧病灶分割
    """

    def __init__(self, samples, T=4):
        self.samples = samples
        self.T = T

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        d = self.samples[idx]["case_dir"]
        frames = []
        for t in range(self.T):
            f = np.load(os.path.join(d, f"frame_{t}.npy")).astype(np.float32)
            frames.append(f)
        frames = np.stack(frames, axis=0)  # (T,H,W)
        frames = (frames - 30.0) / (200.0 - 30.0)  # 归一化
        mask = np.load(os.path.join(d, "mask.npy")).astype(np.int64)  # (H,W)
        return (torch.from_numpy(frames).unsqueeze(1),   # (T,1,H,W)
                torch.from_numpy(mask).unsqueeze(0))      # (1,H,W)


def main():
    ap = argparse.ArgumentParser(description="阴道管数据准备")
    ap.add_argument("--root", required=True, help="数据输出根目录")
    ap.add_argument("--out_csv", default="vagina_manifest.csv")
    ap.add_argument("--make_synthetic", action="store_true")
    ap.add_argument("--n_samples", type=int, default=60)
    ap.add_argument("--size", default="64,64", help="图像尺寸 (H,W)")
    ap.add_argument("--T", type=int, default=4, help="时序帧数")
    args = ap.parse_args()

    size = tuple(int(x) for x in args.size.split(","))
    if args.make_synthetic:
        samples = generate_synthetic_data(args.root, n_samples=args.n_samples,
                                          size=size, T=args.T)
        write_manifest(samples, args.out_csv)
    else:
        if not os.path.exists(args.out_csv):
            print("[错误] 未提供 --make_synthetic 且 manifest 不存在")
            return
        samples = load_samples(args.out_csv)

    ds = VaginaDataset(samples, T=args.T)
    print("\n冒烟测试（第 1 个）:")
    frames, mask = ds[0]
    print(f"  frames {tuple(frames.shape)} 范围 [{frames.min():.2f},{frames.max():.2f}] "
          f"mask {tuple(mask.shape)} 前景像素 {int(mask.sum())}")


if __name__ == "__main__":
    main()
