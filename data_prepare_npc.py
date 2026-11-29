"""鼻咽癌多模态 MRI 分割数据准备（专利 ZL202210817199.1 复现用）

================ 数据方案 ================
无公开鼻咽癌多模态 MRI 数据集，采用"程序合成 3D 多模态脑肿瘤样体积"做冒烟测试，
结构完全对齐真实代理数据集 BraTS（T1 / T1c / T2 + 分割 mask）：

  1. 生成平滑随机场模拟脑组织背景
  2. 在随机位置放置一个高亮椭球模拟肿瘤，三种模态均呈现高信号（T1c 最亮）
  3. mask 在肿瘤区域为 1，其余为 0

真实数据扩展：BraTS 下载后（nii.gz），只需按 t1/t1c/t2 三模态 + seg 保存为 .npy，
复用同一 manifest 与 NPCDataset 即可。

用法：
    python data_prepare_npc.py --root ./npc_syn --make_synthetic --out_csv npc_manifest.csv
"""
import argparse
import csv
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import gaussian_filter


def _smooth_field(shape, rng, sigma=3.0):
    """生成平滑随机场模拟脑组织背景。"""
    field = rng.normal(0, 1, shape)
    return gaussian_filter(field, sigma=sigma)


def _ellipsoid_mask(shape, center, radii):
    """生成椭球二值 mask。"""
    D, H, W = shape
    z, y, x = np.ogrid[0:D, 0:H, 0:W]
    mask = (((z - center[0]) / radii[0]) ** 2 +
            ((y - center[1]) / radii[1]) ** 2 +
            ((x - center[2]) / radii[2]) ** 2) <= 1.0
    return mask.astype(np.float32)


def generate_synthetic_data(root, n_samples=40, size=(32, 32, 32), seed=42):
    """生成合成 3D 多模态 MRI 体积，目录结构: root/case_%03d/{t1,t1c,t2,mask}.npy"""
    rng = np.random.RandomState(seed)
    D, H, W = size
    os.makedirs(root, exist_ok=True)
    samples = []
    for i in range(n_samples):
        base = _smooth_field(size, rng) * 10 + 100          # 脑组织背景 ~N(100,10)
        # 随机肿瘤中心与半径
        center = (rng.uniform(D * 0.3, D * 0.7),
                  rng.uniform(H * 0.3, H * 0.7),
                  rng.uniform(W * 0.3, W * 0.7))
        radii = (rng.uniform(3, 5), rng.uniform(3, 5), rng.uniform(3, 5))
        tumor = _ellipsoid_mask(size, center, radii)

        # 三种模态：肿瘤区域高信号，T1c 对比度最强
        t1 = base + tumor * rng.uniform(40, 60)
        t1c = base + tumor * rng.uniform(80, 110)
        t2 = base + tumor * rng.uniform(60, 85)

        case_dir = os.path.join(root, f"case_{i:03d}")
        os.makedirs(case_dir, exist_ok=True)
        np.save(os.path.join(case_dir, "t1.npy"), t1.astype(np.float32))
        np.save(os.path.join(case_dir, "t1c.npy"), t1c.astype(np.float32))
        np.save(os.path.join(case_dir, "t2.npy"), t2.astype(np.float32))
        np.save(os.path.join(case_dir, "mask.npy"), (tumor > 0.5).astype(np.int64))
        samples.append({"case_dir": case_dir})
    print(f"已生成 {len(samples)} 个合成 3D 体积 -> {root}")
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


class NPCDataset(Dataset):
    """鼻咽癌 3 模态 MRI 分割数据集。

    __getitem__ 返回 (volume, mask)：
        volume : (3, D, H, W) float32，归一化到 [0,1]（T1/T1c/T2）
        mask   : (D, H, W) int64，前景(肿瘤)=1 / 背景=0
    """

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        d = self.samples[idx]["case_dir"]
        t1 = np.load(os.path.join(d, "t1.npy")).astype(np.float32)
        t1c = np.load(os.path.join(d, "t1c.npy")).astype(np.float32)
        t2 = np.load(os.path.join(d, "t2.npy")).astype(np.float32)
        mask = np.load(os.path.join(d, "mask.npy")).astype(np.int64)

        vol = np.stack([t1, t1c, t2], axis=0)  # (3, D, H, W)
        # 归一化（按全体积 min/max，简化处理）
        vmin, vmax = vol.min(), vol.max()
        vol = (vol - vmin) / max(vmax - vmin, 1e-6)

        return torch.from_numpy(vol), torch.from_numpy(mask)


def main():
    ap = argparse.ArgumentParser(description="鼻咽癌 MRI 数据准备")
    ap.add_argument("--root", required=True, help="数据输出根目录")
    ap.add_argument("--out_csv", default="npc_manifest.csv", help="清单输出路径")
    ap.add_argument("--make_synthetic", action="store_true", help="生成合成 3D 体积")
    ap.add_argument("--n_samples", type=int, default=40)
    ap.add_argument("--size", default="32,32,32", help="体积尺寸 (D,H,W)")
    args = ap.parse_args()

    size = tuple(int(x) for x in args.size.split(","))
    if args.make_synthetic:
        samples = generate_synthetic_data(args.root, n_samples=args.n_samples, size=size)
        write_manifest(samples, args.out_csv)
    else:
        if not os.path.exists(args.out_csv):
            print("[错误] 未提供 --make_synthetic 且 manifest 不存在")
            return
        samples = load_samples(args.out_csv)

    ds = NPCDataset(samples)
    print("\n冒烟测试（第 1 个）:")
    vol, mask = ds[0]
    print(f"  volume {tuple(vol.shape)} 范围 [{vol.min():.2f},{vol.max():.2f}] "
          f"mask {tuple(mask.shape)} 前景像素 {int(mask.sum())}")


if __name__ == "__main__":
    main()
