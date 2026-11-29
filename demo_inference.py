"""本地端到端推理演示：加载 3 个已训练权重，在合成样本上推理并可视化。

先训练（得到权重），再运行本脚本：
  python data_prepare_eye.py --root ./eye_syn --make_synthetic --out_csv eye_manifest.csv
  python train_eye.py --manifest eye_manifest.csv --epochs 20
  python data_prepare_npc.py --root ./npc_syn --make_synthetic --out_csv npc_manifest.csv
  python train_npc.py --manifest npc_manifest.csv --epochs 30
  python data_prepare_vagina.py --root ./vagina_syn --make_synthetic --out_csv vagina_manifest.csv
  python train_vagina.py --manifest vagina_manifest.csv --epochs 30
  python demo_inference.py

输出可视化结果到 demo_output/：
  eye_clear.png / eye_occluded.png / npc_slice.png / vagina_mask.png
"""
import argparse
import os

import cv2
import numpy as np

from serve.engine import build_engine
from data_prepare_eye import _draw_face, apply_occlusion
from data_prepare_npc import _smooth_field, _ellipsoid_mask
from data_prepare_vagina import _tube_frame, _add_lesion


def _dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    return 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)


def demo_eye(engine, out_dir):
    rng = np.random.RandomState(7)
    H = W = 128
    img, left, right = _draw_face(rng, H, W)          # BGR
    for name, im in [("clear", img.copy()),
                     ("occluded", apply_occlusion(img.copy(), [left, right], rng))]:
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        res = engine.predict(rgb)
        kp = res["keypoints"]
        for nx, ny in ((kp[0], kp[1]), (kp[2], kp[3])):
            cv2.circle(im, (int(nx * W), int(ny * H)), 3, (0, 255, 0), -1)
        label = "OCCLUDED" if res["occluded"] else "CLEAR"
        cv2.putText(im, f"{label} {res['confidence']:.2f}", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(out_dir, f"eye_{name}.png"), im)
        print(f"[eye/{name}] 预测 label={res['label']} 置信度={res['confidence']:.3f} "
              f"双眼坐标={res['keypoints']}")


def demo_npc(engine, out_dir):
    rng = np.random.RandomState(3)
    D = H = W = 32
    base = _smooth_field((D, H, W), rng) * 10 + 100
    center = (16, 16, 16)
    radii = (4, 4, 4)
    tumor = _ellipsoid_mask((D, H, W), center, radii)
    vol = np.stack([base + tumor * 50, base + tumor * 100, base + tumor * 75],
                   axis=0).astype(np.float32)

    mask = engine.predict(vol)
    gt = (tumor > 0.5).astype(np.int64)

    # 可视化 t1c 中间切片 + 预测 mask 叠加
    img = vol[1, D // 2].astype(np.uint8)
    color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    color[mask[D // 2] > 0] = (0, 0, 255)
    cv2.imwrite(os.path.join(out_dir, "npc_slice.png"), color)
    print(f"[npc] 前景体素 pred={int(mask.sum())} gt={int(gt.sum())} "
          f"Dice={_dice(mask, gt):.4f}")


def demo_vagina(engine, out_dir):
    rng = np.random.RandomState(5)
    H = W = 64
    T = 4
    y_center, radius, lesion_cx = H / 2, 8, 40
    frames, gt = [], None
    ref = T // 2
    for t in range(T):
        img, center = _tube_frame(H, W, y_center, radius, 2 * np.pi * t / T, rng)
        lm = _add_lesion(img, center, lesion_cx, radius, rng)
        frames.append(img)
        if t == ref:
            gt = (lm > 0.5).astype(np.int64)
    frames = np.stack(frames).astype(np.float32)  # (T,H,W)

    mask = engine.predict(frames)
    print(f"[vagina] U-Net 初始分割 Dice={_dice(mask, gt):.4f}")

    # 专利忠实后处理流水线（图割 + 拓扑约束 + 贝塞尔 + 网格细化 + 渲染）
    from vagina_seg_pipeline import cooperative_pipeline
    res = cooperative_pipeline(frames[ref], mask, gt=gt)
    final = res["final_mask"]
    cv2.imwrite(os.path.join(out_dir, "vagina_mask.png"), res["visual"])
    print(f"[vagina] 协同分割流水线 Dice={_dice(final, gt):.4f} "
          f"(拓扑约束更新 {res['topo_updates']} 次, "
          f"先验曲线 {len(res['prior_curve'])} 点 -> 细化 {len(res['refined_curve'])} 点)")


def main():
    ap = argparse.ArgumentParser(description="本地推理演示")
    ap.add_argument("--eye_ckpt", default="checkpoints_eye/best.pth")
    ap.add_argument("--npc_ckpt", default="checkpoints_npc/best.pth")
    ap.add_argument("--vagina_ckpt", default="checkpoints_vagina/best.pth")
    ap.add_argument("--out_dir", default="demo_output")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("== 眼部遮挡 ==")
    demo_eye(build_engine("eye", args.eye_ckpt, args.device), args.out_dir)

    print("== 鼻咽癌分割 ==")
    demo_npc(build_engine("npc", args.npc_ckpt, args.device), args.out_dir)

    print("== 阴道管分割 ==")
    demo_vagina(build_engine("vagina", args.vagina_ckpt, args.device), args.out_dir)

    print(f"\n可视化结果已保存到 {args.out_dir}/")


if __name__ == "__main__":
    main()
