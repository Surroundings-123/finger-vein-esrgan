"""本地端到端推理演示：加载 5 个专利的已训练权重，推理并可视化。

输出可视化结果到 demo_output/：
  vein_enhance.png / vein_invariance.png  专利1 静脉识别（IRCNN 增强 + 不变性相似度）
  sr_compare.png                          专利2 ESRGAN 超分（LR vs SR 对比）
  eye_clear.png / eye_occluded.png        专利3 眼部遮挡
  npc_slice.png                           专利4 鼻咽癌分割
  vagina_mask.png                         专利5 阴道管协同分割
"""
import argparse
import glob
import os
import re

import cv2
import numpy as np
import torch

from serve.engine import build_engine
from data_prepare_eye import _draw_face, apply_occlusion
from data_prepare_npc import _smooth_field, _ellipsoid_mask
from data_prepare_vagina import _tube_frame, _add_lesion


def _dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    return 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)


def _vein_feat(model, path):
    """与训练一致的预处理：灰度 -> (150,300) -> /255 -> 3通道 -> IRCNN+骨干特征"""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (300, 150), interpolation=cv2.INTER_CUBIC)
    x = np.repeat((img.astype(np.float32) / 255.0)[np.newaxis], 3, axis=0)
    t = torch.from_numpy(x)[None]
    with torch.no_grad():
        if model.enhance is not None:
            t = model.enhance(t)
        f = torch.flatten(model.backbone(t), 1)
    return f[0].numpy(), img


def _cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def demo_vein(ckpt, sample_dir, out_dir):
    """专利1（路线B）：IRCNN 增强可视化 + 同一身份跨扰动特征相似度。"""
    from train_vein import VeinClassifier
    paths = sorted(glob.glob(os.path.join(sample_dir, "*.png")))
    if not os.path.exists(ckpt) or not paths:
        print(f"[vein] 跳过：权重 {ckpt} 或样例目录 {sample_dir} 不存在")
        return
    model = VeinClassifier(num_classes=100, use_enhance=True)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    ref_feat, ref_img = _vein_feat(model, paths[0])

    # IRCNN 增强前后对比
    x = np.repeat((ref_img.astype(np.float32) / 255.0)[np.newaxis], 3, axis=0)
    with torch.no_grad():
        enh = model.enhance(torch.from_numpy(x)[None])
    enh_img = (enh.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
    pair = np.hstack([cv2.cvtColor(ref_img, cv2.COLOR_GRAY2BGR),
                      cv2.cvtColor(enh_img, cv2.COLOR_RGB2BGR)])
    cv2.putText(pair, "Input", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(pair, "IRCNN Enhanced", (ref_img.shape[1] + 5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(os.path.join(out_dir, "vein_enhance.png"), pair)

    # 同一身份跨扰动相似度（按扰动类型统计）
    groups, tiles = {}, [ref_img]
    for p in paths[1:]:
        m = re.search(r"_\d+_(\w+)\.png", p)
        if not m:
            continue
        groups.setdefault(m.group(1), []).append(_cos(ref_feat, _vein_feat(model, p)[0]))
    picks = {"Rotate": None, "Scale": None, "OpticalBlur": None}
    for p in paths[1:]:
        m = re.search(r"_\d+_(\w+)\.png", p)
        if m and m.group(1) in picks and picks[m.group(1)] is None:
            picks[m.group(1)] = p
    for var, p in picks.items():
        if p is None:
            continue
        f, im = _vein_feat(model, p)
        tiles.append(im)
    row = np.hstack([cv2.cvtColor(t, cv2.COLOR_GRAY2BGR) for t in tiles])
    cv2.putText(row, "Reference", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    for i, (var, p) in enumerate(picks.items()):
        if p is None:
            continue
        f, _ = _vein_feat(model, p)
        cv2.putText(row, f"{var} sim={_cos(ref_feat, f):.3f}",
                    (ref_img.shape[1] * (i + 1) + 5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(os.path.join(out_dir, "vein_invariance.png"), row)

    for var, sims in groups.items():
        print(f"[vein] 同一身份 {var:12s} 相似度 mean={np.mean(sims):.3f} "
              f"min={np.min(sims):.3f}")


def demo_sr(ckpt, sample_dir, out_dir, device):
    """专利2：低清输入 -> ESRGAN 4倍超分对比（以静脉样例图为输入）。"""
    from video_sr_pipeline import load_generator, repair_frame
    paths = sorted(glob.glob(os.path.join(sample_dir, "*.png")))
    if not os.path.exists(ckpt) or not paths:
        print(f"[sr] 跳过：权重 {ckpt} 或样例目录 {sample_dir} 不存在")
        return
    model = load_generator(ckpt, scale=4, device=device)
    hr = cv2.imread(paths[0])
    h, w = hr.shape[:2]
    lr = cv2.resize(hr, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    sr = repair_frame(model, lr, device)
    lr_up = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)

    def psnr(a, b):
        return float(cv2.PSNR(a, b))
    print(f"[sr] PSNR: 双三次上采样 {psnr(lr_up, hr):.2f} dB -> "
          f"ESRGAN 超分 {psnr(sr, hr):.2f} dB")

    comp = np.hstack([lr_up, sr])
    cv2.putText(comp, "LR x4 (bicubic)", (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2)
    cv2.putText(comp, "ESRGAN SR x4", (w + 5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(out_dir, "sr_compare.png"), comp)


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
    ap.add_argument("--vein_ckpt", default="checkpoints_vein/best.pth")
    ap.add_argument("--esrgan_ckpt", default="checkpoints_esrgan/generator_epoch50.pth")
    ap.add_argument("--vein_sample_dir",
                    default="FingerVeinSyn-5M/FingerVeinSyn5M/raw_images/example")
    ap.add_argument("--eye_ckpt", default="checkpoints_eye/best.pth")
    ap.add_argument("--npc_ckpt", default="checkpoints_npc/best.pth")
    ap.add_argument("--vagina_ckpt", default="checkpoints_vagina/best.pth")
    ap.add_argument("--out_dir", default="demo_output")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("== 静脉识别（路线B） ==")
    demo_vein(args.vein_ckpt, args.vein_sample_dir, args.out_dir)

    print("== 视频超分 ==")
    demo_sr(args.esrgan_ckpt, args.vein_sample_dir, args.out_dir, device)

    print("== 眼部遮挡 ==")
    demo_eye(build_engine("eye", args.eye_ckpt, args.device), args.out_dir)

    print("== 鼻咽癌分割 ==")
    demo_npc(build_engine("npc", args.npc_ckpt, args.device), args.out_dir)

    print("== 阴道管分割 ==")
    demo_vagina(build_engine("vagina", args.vagina_ckpt, args.device), args.out_dir)

    print(f"\n可视化结果已保存到 {args.out_dir}/")


if __name__ == "__main__":
    main()
