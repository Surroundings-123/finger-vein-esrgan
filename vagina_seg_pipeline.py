"""阴道管协同分割 · 专利忠实后处理流水线（专利 ZL202411915390.5 / CN119741495B）

可训练核心（多通道特征提取 + LSTM 时序 + U-Net 初始病灶分割）位于
models/vagina_seg.py + train_vagina.py；本文件实现专利权利要求 3~8 中
非可训练的后处理阶段，与可训练核心串联成完整"协同分割"流水线：

  1) 初始病灶区域图像 + 初始病灶分割边界曲线（U-Net 输出 -> 轮廓提取，权利要求 3）
  2) 最小图割 + 多方向协同分析 + 适应性拓扑约束优化（权利要求 4）
  3) 贝塞尔先验曲线 + 曲线残差修正 + 曲率分布 + 自适应网格细化（权利要求 5）
  4) 先验曲率分布 + 曲率能量泛函 + 图割再分割（权利要求 6）
  5) 高斯平滑 + 形态学开闭运算 + 分割精度校验 + 图像增强渲染（权利要求 8）

用法（先训练得到 U-Net 权重，再串后处理）：
    python demo_inference.py          # 内部调用 cooperative_pipeline()
    python vagina_seg_pipeline.py     # 独立冒烟测试（合成管状图）
"""
import math

import cv2
import numpy as np

# ---------------- 通用工具 ----------------


def dice_score(pred, gt):
    """交并比相关的 Dice 分割精度（权利要求 4/8 中的精度度量）。"""
    pred, gt = pred.astype(bool), gt.astype(bool)
    return float(2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1))


def to_uint8(img):
    """任意灰度图 -> uint8 三通道（grabCut 需要 8UC3）。"""
    img = np.asarray(img, dtype=np.float32)
    lo, hi = float(img.min()), float(img.max())
    img = (img - lo) / max(hi - lo, 1e-6) * 255.0
    return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def extract_boundary_points(mask):
    """权利要求 3：初始病灶分割边界曲线提取（轮廓 -> 有序离散点序列）。"""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    c = max(contours, key=cv2.contourArea)
    return c.reshape(-1, 2).astype(np.float32)


# ---------------- 权利要求 4：图割 + 多方向协同 + 拓扑约束 ----------------


def graph_cut(img_u8, mask, iters=2, band=6):
    """最小图割分割（权利要求 4，OpenCV grabCut 实现）。

    在初始适应性拓扑约束下进行：远离当前分割的区域设为确定背景（约束域），
    内部腐蚀区为确定前景，边缘带为可能前景，跑 max-flow/min-cut 得到
    优化割集 -> 分割结果。
    """
    h, w = mask.shape[:2]
    mask = (mask > 0).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    gc = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc[cv2.dilate(mask, k, iterations=band) == 0] = cv2.GC_BGD  # 拓扑约束域
    gc[mask > 0] = cv2.GC_PR_FGD
    inner = cv2.erode(mask, k)
    gc[inner > 0] = cv2.GC_FGD
    if (gc == cv2.GC_FGD).sum() == 0 and (mask > 0).any():
        gc[mask > 0] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_u8, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    out = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 1, 0)
    return out.astype(np.uint8)


def intersection_over_union(a, b):
    """交并比（权利要求 4 的阈值校验度量）。"""
    a, b = a.astype(bool), b.astype(bool)
    union = (a | b).sum()
    return float((a & b).sum() / max(union, 1))


def _boundary_band(mask, width=2):
    """病灶边界带（膨胀 - 腐蚀），用于多方向特征分析。"""
    k = np.ones((3, 3), np.uint8)
    m = mask.astype(np.uint8)
    return cv2.dilate(m, k, iterations=width) - cv2.erode(m, k, iterations=width)


def multi_direction_analysis(img_u8, mask, angles=(0, 45, 90, 135)):
    """权利要求 4：多方向协同分析 —— 边界带上各方向梯度特征 + 一致性判断。

    返回 (方向分析结果 dict, 是否满足预设一致性差异范围)。
    """
    gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    band = _boundary_band(mask) > 0
    results = {}
    for a in angles:
        t = np.deg2rad(a)
        d = np.abs(gx * np.cos(t) + gy * np.sin(t))
        results[a] = float(d[band].mean()) if band.any() else 0.0
    vals = np.array(list(results.values()))
    consistent = bool(vals.std() <= 0.5 * max(vals.mean(), 1e-6))
    return results, consistent


def optimize_topology_constraint(img_u8, mask, max_updates=3, iou_thr=0.6):
    """权利要求 4：初始/优化适应性拓扑约束迭代。

    循环：最小图割 -> 与初始分割计算交并比 -> 多方向协同分析；
    一致性满足且交并比大于阈值，则当前约束即为优化适应性拓扑约束；
    不满足则把各方向分析结果做注意力加权，与当前约束加权融合得到新约束，
    实时统计更新次数，直到一致或达到预设次数阈值。

    返回 (优化后 mask, 方向分析结果, 更新次数)。
    """
    mask0 = (mask > 0).astype(np.uint8)
    cur = mask0
    best, best_iou = None, iou_thr  # 记录交并比达标的最佳图割结果
    updates = 0
    results = {}
    while True:
        refined = graph_cut(img_u8, cur)
        if (refined > 0).sum() == 0:      # 图割退化保护
            refined = cur
        iou = intersection_over_union(mask0, refined)
        if iou >= iou_thr and iou > best_iou:
            best, best_iou = refined, iou
        results, consistent = multi_direction_analysis(img_u8, refined)
        if consistent and iou >= iou_thr:
            return refined, results, updates
        if updates >= max_updates:
            # 达到次数阈值：返回交并比达标的最佳结果，否则保持初始约束
            return (best if best is not None else mask0), results, updates
        # 方向分析结果不满足一致性：注意力加权融合 -> 新的适应性拓扑约束
        vals = np.array(list(results.values()))
        wts = np.exp(vals - vals.max())
        wts = wts / wts.sum()
        gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        fused = sum(w * np.abs(gx * np.cos(np.deg2rad(a)) +
                               gy * np.sin(np.deg2rad(a)))
                    for w, a in zip(wts, results))
        thr = np.percentile(fused[cur > 0], 30) if (cur > 0).any() \
            else fused.mean()
        attn_region = (fused > thr).astype(np.uint8)
        new_mask = (refined & attn_region)
        cur = new_mask if (new_mask > 0).sum() > 0 else refined
        updates += 1


# ---------------- 权利要求 5：贝塞尔先验曲线 + 自适应网格细化 ----------------


def _fit_single_segment(pts, degree, n_out):
    """单段贝塞尔最小二乘拟合（Bernstein 基 + 弦长参数化）。"""
    if len(pts) < degree + 1:
        return pts
    d = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1)])
    t = d / max(d[-1], 1e-9)

    def bernstein(ts):
        cols = [math.comb(degree, k) * ts ** k * (1 - ts) ** (degree - k)
                for k in range(degree + 1)]
        return np.stack(cols, axis=1)

    ctrl, *_ = np.linalg.lstsq(bernstein(t), pts, rcond=None)
    return bernstein(np.linspace(0, 1, n_out)) @ ctrl


def fit_bezier_curve(points, degree=3, n_out=64, n_segments=4):
    """权利要求 5：离散点 -> 贝塞尔先验曲线。

    闭合轮廓按序均分为 n_segments 段，每段独立做三次贝塞尔最小二乘拟合
    （末段连回起点闭合），拼接为先验曲线。
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < n_segments * (degree + 1):
        return _fit_single_segment(pts, degree, n_out).astype(np.float32)
    closed = np.vstack([pts, pts[:1]])              # 闭合
    seg_size = len(closed) // n_segments
    per_seg = max(4, n_out // n_segments)
    curves = []
    for s in range(n_segments):
        i0 = s * seg_size
        i1 = len(closed) - 1 if s == n_segments - 1 else (s + 1) * seg_size
        curves.append(_fit_single_segment(closed[i0:i1 + 1], degree, per_seg))
    out = np.vstack([c if i == 0 else c[1:] for i, c in enumerate(curves)])
    return out.astype(np.float32)


def curvature_distribution(pts):
    """权利要求 5/6：离散曲线曲率分布（Menger 曲率）。"""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        return np.zeros(len(pts), dtype=np.float32)
    p0, p1, p2 = pts[:-2], pts[1:-1], pts[2:]
    a = np.linalg.norm(p1 - p0, axis=1)
    b = np.linalg.norm(p2 - p1, axis=1)
    c = np.linalg.norm(p2 - p0, axis=1)
    # 2D 叉积（避免 np.cross 对 2D 向量的弃用警告）
    v1, v2 = p1 - p0, p2 - p1
    area2 = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    denom = a * b * c
    k = np.where(denom > 1e-9, 2.0 * area2 / denom, 0.0)
    return np.r_[k[:1], k, k[-1:]].astype(np.float32)


def adaptive_mesh_refine(pts, curv, top_ratio=0.3):
    """权利要求 5：自适应网格细化 —— 在高曲率点/拐点区域插入细分点。"""
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) < 3:
        return pts
    thr = np.quantile(curv, 1.0 - top_ratio)
    refined = [pts[0]]
    for i in range(1, len(pts)):
        high = curv[i] >= thr or curv[i - 1] >= thr
        if high:
            refined.append(((pts[i - 1] + pts[i]) / 2.0).astype(np.float32))
        refined.append(pts[i])
    return np.stack(refined, axis=0)


def curve_error_distribution(prior_pts, refined_pts):
    """权利要求 5：先验曲线与细化分割曲线的误差分布（最近邻距离）。"""
    if len(prior_pts) == 0 or len(refined_pts) == 0:
        return np.zeros(1, dtype=np.float32), False
    d = np.linalg.norm(np.asarray(prior_pts)[:, None] -
                       np.asarray(refined_pts)[None, :], axis=2)
    errs = d.min(axis=1).astype(np.float32)
    ok = bool(errs.mean() <= max(2.0, errs.std() * 3))
    return errs, ok


# ---------------- 权利要求 6：曲率能量泛函 + 图割再分割 ----------------


def curvature_energy_segmentation(img_u8, mask, prior_pts, curv, iou_thr=0.6):
    """权利要求 6：基于先验曲率分布的曲率能量泛函图割再分割。

    曲率变化函数作为正则项：高曲率处边界能量权重更大。此处以曲率加权
    渲染先验曲线构造边界约束图，与当前分割融合后再跑最小图割，
    作为变分能量泛函极值的数值近似；再分割结果与输入分割交并比不达标时回退。
    """
    mask = (mask > 0).astype(np.uint8)
    if len(prior_pts) < 2:
        return graph_cut(img_u8, mask)
    h, w = mask.shape[:2]
    weight = np.ones(len(prior_pts), dtype=np.float32)
    if len(curv) == len(prior_pts) and curv.max() > 0:
        weight = 1.0 + 2.0 * curv / curv.max()      # 曲率变化函数权重
    prior_map = np.zeros((h, w), dtype=np.float32)
    pts = np.clip(prior_pts, 0, [w - 1, h - 1]).astype(np.int32)
    for i in range(1, len(pts)):
        cv2.line(prior_map, tuple(pts[i - 1]), tuple(pts[i]),
                 float(weight[i]), thickness=2)
    # 曲率先验约束下的初始估计：原分割 + 其邻域内的先验边界带（不外扩）
    near = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    init = ((mask > 0) |
            ((prior_map > prior_map.max() * 0.5) & (near > 0))).astype(np.uint8)
    refined = graph_cut(img_u8, init)
    if (refined > 0).sum() == 0 or \
            intersection_over_union(mask, refined) < iou_thr:
        return mask
    return refined


# ---------------- 权利要求 8：增强渲染 ----------------


def enhance_render(img_u8, mask, gt=None, expect_dice=0.6, max_rounds=3):
    """权利要求 8：高斯平滑 + 形态学开闭运算 + 分割精度校验 + 增强渲染。

    返回 (修正后的目标病灶区域图像, 阴道管病灶视觉图像)。
    """
    k = np.ones((3, 3), np.uint8)
    cur = (mask > 0).astype(np.uint8)
    for _ in range(max_rounds):
        sm = cv2.GaussianBlur(cur.astype(np.float32), (3, 3), 0)
        m = (sm > 0.4).astype(np.uint8)          # 高斯平滑滤波
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)    # 形态学开运算
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)   # 形态学闭运算
        if (m > 0).sum() == 0:                   # 退化保护
            m = cur
        if gt is None or dice_score(m, gt) >= expect_dice:
            cur = m
            break
        cur = m
    vis = img_u8.copy()
    overlay = vis.copy()
    overlay[cur > 0] = (0, 0, 255)
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)
    return cur, vis


# ---------------- 顶层协同分割流水线 ----------------


def cooperative_pipeline(img, init_mask, gt=None):
    """阴道管协同分割完整流水线（可训练核心输出 -> 专利后处理）。

    img      : 参考帧灰度图 (H, W)，任意值域
    init_mask: U-Net 初始病灶分割 (H, W) 0/1
    gt       : 可选金标准，用于精度校验
    返回 dict，含各阶段中间产物与最终结果。
    """
    img_u8 = to_uint8(img)
    init_mask = (init_mask > 0).astype(np.uint8)

    # 权利要求 3：初始病灶分割边界曲线
    boundary = extract_boundary_points(init_mask)

    # 权利要求 4：图割 + 多方向协同 -> 优化适应性拓扑约束
    topo_mask, dir_results, n_updates = optimize_topology_constraint(
        img_u8, init_mask)

    # 权利要求 5：贝塞尔先验曲线 + 曲率分布 + 自适应网格细化
    prior = fit_bezier_curve(extract_boundary_points(topo_mask))
    curv = curvature_distribution(prior)
    refined_pts = adaptive_mesh_refine(prior, curv)
    errs, err_ok = curve_error_distribution(prior, refined_pts)

    # 权利要求 6：先验曲率分布 + 曲率能量泛函图割再分割
    final_mask = curvature_energy_segmentation(img_u8, topo_mask, prior, curv)

    # 权利要求 8：增强渲染 -> 阴道管病灶视觉图像
    final_mask, visual = enhance_render(img_u8, final_mask, gt)

    return {
        "boundary_curve": boundary,          # 初始病灶分割边界曲线
        "topo_mask": topo_mask,              # 拓扑约束优化后的分割
        "direction_results": dir_results,    # 多方向协同分析结果
        "topo_updates": n_updates,           # 约束更新次数
        "prior_curve": prior,                # 贝塞尔先验曲线
        "refined_curve": refined_pts,        # 自适应网格细化曲线
        "curve_error_ok": err_ok,            # 误差分布是否满足条件
        "final_mask": final_mask,            # 目标病灶区域图像
        "visual": visual,                    # 阴道管病灶视觉图像
    }


if __name__ == "__main__":
    # 独立冒烟测试：合成管状图 + 椭圆病灶，验证全流水线跑通
    from data_prepare_vagina import _tube_frame, _add_lesion

    rng = np.random.RandomState(5)
    H = W = 64
    img, center = _tube_frame(H, W, H / 2, 8, 0.0, rng)
    gt = _add_lesion(img.copy(), center, 40, 8, rng)
    # 模拟 U-Net 初始分割：病灶区域带噪声的粗略 mask
    init = cv2.dilate(gt.astype(np.uint8), np.ones((3, 3), np.uint8))

    res = cooperative_pipeline(img, init, gt=gt)
    print("边界曲线点数:", len(res["boundary_curve"]))
    print("拓扑约束更新次数:", res["topo_updates"])
    print("先验曲线点数:", len(res["prior_curve"]),
          "细化后:", len(res["refined_curve"]))
    print("误差分布满足条件:", res["curve_error_ok"])
    print("初始 Dice:", round(dice_score(init, gt), 4))
    print("流水线 Dice:", round(dice_score(res["final_mask"], gt), 4))
    cv2.imwrite("vagina_pipeline_smoke.png", res["visual"])
    print("可视化已保存: vagina_pipeline_smoke.png")
