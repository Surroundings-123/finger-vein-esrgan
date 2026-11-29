"""眼部遮挡检测数据集：程序合成人脸 + 遮挡块（专利 ZL201910343779.X 复现用）

================ 数据方案 ================
专利场景为"睁一只眼遮一只眼"的视力测试遮挡检测。无公开现成图集，故采用
"公开人脸图 / 程序合成人脸 + 程序贴遮挡块"的方式合成标注：

  1. 生成人脸样图（肤色椭圆 + 双眼 + 眉毛），并记录双眼中心坐标（作为定位监督）
  2. 随机在左眼/右眼/双眼上贴黑色遮挡块，生成"遮挡"正样本；不贴则为"未遮挡"负样本
  3. 输出 manifest.csv（path, label, lx, ly, rx, ry）+ 图像文件

真实人脸数据扩展：若后续拿到公开人脸图（LFW/WIDER FACE），可用 MTCNN 检测眼睛
中心，再调用 apply_occlusion() 贴遮挡块，即可复用同一套标注格式与训练管线。

用法：
    python data_prepare_eye.py --root ./eye_syn --make_synthetic --out_csv eye_manifest.csv
"""
import argparse
import csv
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------
# 合成人脸生成
# ---------------------------------------------------------------------------
def _draw_face(rng, H, W):
    """绘制一张程序人脸，返回 (img, 左眼像素中心, 右眼像素中心)。"""
    img = np.full((H, W, 3), 235, dtype=np.uint8)  # 浅色背景
    cx = W / 2.0 + rng.uniform(-4, 4)
    cy = H / 2.0 + rng.uniform(-4, 4)
    face_w = W * rng.uniform(0.60, 0.70)
    face_h = H * rng.uniform(0.74, 0.84)

    # 肤色椭圆脸
    cv2.ellipse(img, (int(cx), int(cy)), (int(face_w / 2), int(face_h / 2)),
                0, 0, 360, (205, 175, 155), -1)

    eye_y = cy - face_h * 0.12
    eye_dx = face_w * 0.15
    eye_r = max(2, int(face_w * 0.055))
    left = (cx - eye_dx, eye_y)
    right = (cx + eye_dx, eye_y)

    # 眉毛
    brow_dy = eye_r * 2.6
    for sx in (-1, 1):
        bx = cx + sx * eye_dx
        cv2.line(img, (int(bx - eye_r), int(eye_y - brow_dy)),
                 (int(bx + eye_r), int(eye_y - brow_dy)), (90, 70, 60), 2)

    # 眼睛：白色巩膜 + 深色瞳孔
    for (ex, ey) in (left, right):
        cv2.circle(img, (int(ex), int(ey)), eye_r, (255, 255, 255), -1)
        cv2.circle(img, (int(ex), int(ey)), max(1, eye_r // 2), (45, 45, 45), -1)

    return img, left, right


def apply_occlusion(img, centers, rng, block=None):
    """在指定眼部中心贴黑色遮挡块，返回修改后的图像。

    centers : 需要遮挡的眼睛中心列表（像素坐标）
    block   : 遮挡块尺寸 (w, h)，None 则按眼睛半径自适应
    """
    out = img.copy()
    if not centers:
        return out
    if block is None:
        # 遮挡块比眼睛略大，模拟手/贴片遮挡
        b = max(4, int(img.shape[1] * 0.06))
        block = (b * 2, b)
    bw, bh = block
    for (ex, ey) in centers:
        x0 = int(ex - bw / 2)
        y0 = int(ey - bh / 2)
        cv2.rectangle(out, (x0, y0), (x0 + bw, y0 + bh), (25, 25, 25), -1)
    return out


def gaussian_heatmap(size, eyes, sigma=4.0):
    """由双眼归一化坐标生成单通道高斯热力图 GT，shape (1, H, W)。"""
    H, W = size
    hm = np.zeros((H, W), dtype=np.float32)
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    for (nx, ny) in eyes:
        gx = np.exp(-((xs - nx * W) ** 2) / (2 * sigma ** 2))
        gy = np.exp(-((ys - ny * H) ** 2) / (2 * sigma ** 2))
        hm += gy[:, None] * gx[None, :]
    return np.clip(hm, 0.0, 1.0)[None]


# ---------------------------------------------------------------------------
# 数据生成
# ---------------------------------------------------------------------------
def generate_synthetic_data(root, n_samples=800, size=(128, 128),
                            occlude_ratio=0.5, seed=42):
    """生成合成人脸遮挡数据集，目录结构: root/img_%05d.png，并写 manifest。

    每个样本随机决定是否遮挡以及遮挡哪只眼，标签 0=未遮挡 1=遮挡。
    返回样本列表（含双眼归一化坐标）。
    """
    rng = np.random.RandomState(seed)
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)
    H, W = size
    samples = []
    for i in range(n_samples):
        img, left, right = _draw_face(rng, H, W)

        # 归一化坐标
        lx, ly = left[0] / W, left[1] / H
        rx, ry = right[0] / W, right[1] / H

        occlude = rng.rand() < occlude_ratio
        if occlude:
            which = rng.randint(0, 3)  # 0=左眼 1=右眼 2=双眼
            pick = {"0": [left], "1": [right], "2": [left, right]}[str(which)]
            img = apply_occlusion(img, pick, rng)
            label = 1
        else:
            label = 0

        fname = f"img_{i:05d}.png"
        cv2.imwrite(os.path.join(img_dir, fname), img)
        samples.append({"path": os.path.join(img_dir, fname), "label": label,
                        "lx": lx, "ly": ly, "rx": rx, "ry": ry})
    print(f"已生成 {len(samples)} 张合成人脸图 -> {img_dir}")
    return samples


def write_manifest(samples, out_csv):
    """写入 manifest.csv。"""
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "lx", "ly", "rx", "ry"])
        w.writeheader()
        for s in samples:
            w.writerow(s)
    print(f"manifest 已写入: {out_csv}")


def load_samples(manifest):
    """读取 manifest.csv -> 样本列表（path, label, 归一化双眼坐标）。"""
    samples = []
    with open(manifest, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            samples.append({
                "path": row["path"],
                "label": int(row["label"]),
                "lx": float(row["lx"]), "ly": float(row["ly"]),
                "rx": float(row["rx"]), "ry": float(row["ry"]),
            })
    return samples


# ---------------------------------------------------------------------------
# PyTorch 数据集
# ---------------------------------------------------------------------------
class EyeOcclusionDataset(Dataset):
    """眼部遮挡数据集：读取人脸图 + 遮挡标签 + 双眼坐标 + 注意力热力图 GT。

    __getitem__ 返回 (img, label, eyes, heatmap)：
        img     : (3, H, W) float32, [0,1]
        label   : long, 遮挡类别
        eyes    : (4,) float32, 归一化双眼中心 (lx, ly, rx, ry)
        heatmap : (1, H, W) float32, 注意力图 GT
    """

    def __init__(self, samples, size=(128, 128), sigma=4.0):
        self.samples = samples
        self.size = size
        self.sigma = sigma

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = cv2.imread(s["path"], cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {s['path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.size is not None:
            img = cv2.resize(img, (self.size[1], self.size[0]),
                             interpolation=cv2.INTER_CUBIC)

        eyes = np.array([s["lx"], s["ly"], s["rx"], s["ry"]], dtype=np.float32)
        heatmap = gaussian_heatmap(self.size, [(s["lx"], s["ly"]),
                                               (s["rx"], s["ry"])], self.sigma)

        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # (3, H, W)
        return (torch.from_numpy(img), torch.tensor(s["label"], dtype=torch.long),
                torch.from_numpy(eyes), torch.from_numpy(heatmap))


def main():
    ap = argparse.ArgumentParser(description="眼部遮挡数据集准备")
    ap.add_argument("--root", required=True, help="合成数据输出根目录")
    ap.add_argument("--out_csv", default="eye_manifest.csv", help="清单输出路径")
    ap.add_argument("--make_synthetic", action="store_true", help="生成合成人脸遮挡数据")
    ap.add_argument("--n_samples", type=int, default=800, help="合成样本数")
    ap.add_argument("--size", default="128,128", help="图像尺寸 (H,W)")
    ap.add_argument("--occlude_ratio", type=float, default=0.5, help="遮挡样本占比")
    args = ap.parse_args()

    size = tuple(int(x) for x in args.size.split(","))

    if args.make_synthetic:
        samples = generate_synthetic_data(args.root, n_samples=args.n_samples,
                                          size=size, occlude_ratio=args.occlude_ratio)
        write_manifest(samples, args.out_csv)
    else:
        if not os.path.exists(args.out_csv):
            print("[错误] 未提供 --make_synthetic 且 manifest 不存在，请先合成数据")
            return
        samples = load_samples(args.out_csv)

    # 冒烟测试
    ds = EyeOcclusionDataset(samples, size=size)
    print("\n冒烟测试（前 2 张）:")
    for i in range(min(2, len(ds))):
        img, label, eyes, heatmap = ds[i]
        print(f"  [{i}] img {tuple(img.shape)} label {label.item()} "
              f"eyes {eyes.tolist()} heatmap {tuple(heatmap.shape)}")


if __name__ == "__main__":
    main()
