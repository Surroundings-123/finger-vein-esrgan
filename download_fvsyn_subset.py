#!/usr/bin/env python3
"""下载 FingerVeinSyn-5M 前 N 个身份的子集（并发下载 PNG + XML 标注）

关键：绕过 kaggle 1.7.4.5 的单文件下载 bug（它把 file_name 错拼进 URL 路径导致 404）。
正确做法是用 requests 直接请求：
    https://www.kaggle.com/api/v1/datasets/download/{owner}/{dataset}?file_name={URL编码后的完整路径}

为规避 Kaggle 下载端点限流：
    - 并发降到 3
    - 失败按状态码退避重试（429 限流等 60 秒，最多 30 次）

数据来源（官方 GitHub: github.com/EvanWang98/FingerVeinSyn-5M）：
    - 图像 PNG：evanwang98/fingerveinsyn-5m（身份 10001-11000）
    - XML 标注（bbox + 4 个关节腔关键点）：官方放在 evanwang98/fingerveinsyn-5m-part。
      本脚本下完 PNG 后自动探测 Part II 里的 XML 路径并下载；探测失败会告警，
      此时可退回「身份分类」路线（resnet），不影响流程。

数据布局（下载后，可直接对接 prepare_fingerveinsyn.py）：
    {out_dir}/
        raw_images/   10001_001_Shift.png ...
        annotations/  10001_001_Shift.xml ...

用法：
    python download_fvsyn_subset.py [身份数] [输出目录] [--no_ann]
    例：python download_fvsyn_subset.py 100 /root/autodl-tmp/fvsyn
"""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from kaggle.api.kaggle_api_extended import KaggleApi

DS = "evanwang98/fingerveinsyn-5m"
DS_PART = "evanwang98/fingerveinsyn-5m-part"   # 官方 XML 标注所在数据集
BASE = "https://www.kaggle.com/api/v1/datasets/download/" + DS
BASE_PART = "https://www.kaggle.com/api/v1/datasets/download/" + DS_PART

# XML 标注在 Part II 里的候选路径（官方目录结构同 raw_images：annotations/<ID>/<文件>.xml，
# 但 Kaggle 上传布局可能不同，因此用样例文件逐一探测）
ANN_PATTERNS = [
    "annotations/{id}/{name}",
    "{id}/{name}",
    "annotations/{name}",
    "{name}",
    "FingerVeinSyn5M/annotations/{id}/{name}",
]


def _file_url(ds_base, path):
    return ds_base + "?file_name=" + requests.utils.quote(path, safe="")


def download_file(url, path, auth):
    """下载单个文件，带限流退避重试。返回 (成功, 状态码)。"""
    for _ in range(30):
        try:
            r = requests.get(url, auth=auth, timeout=120)
            if r.status_code == 200:
                with open(path, "wb") as fp:
                    fp.write(r.content)
                return True, 200
            if r.status_code == 429:
                time.sleep(60)  # 限流：等 60 秒再试，自动跨过限流窗口
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(10)
                continue
            return False, r.status_code
        except Exception:
            time.sleep(10)
            continue
    return False, -1


def _probe_once(url, auth):
    """探测单个文件是否存在（200=存在），限流自动重试几次。"""
    for _ in range(5):
        try:
            r = requests.get(url, auth=auth, timeout=60)
            if r.status_code == 429:
                time.sleep(60)
                continue
            return r.status_code == 200
        except Exception:
            time.sleep(5)
    return False


def probe_annotation_pattern(auth, samples):
    """用样例文件探测 Part II 数据集里 XML 的路径布局。

    Args:
        samples: [(id, xml_name), ...]，取前 2 个做探测
    Returns:
        命中的 pattern 字符串；全部失败返回 None
    """
    samples = samples[:2]
    for pat in ANN_PATTERNS:
        ok = True
        for iid, name in samples:
            url = _file_url(BASE_PART, pat.format(id=iid, name=name))
            if not _probe_once(url, auth):
                ok = False
                break
        if ok:
            return pat
    return None


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    skip_ann = "--no_ann" in sys.argv
    num_ids = int(pos[0]) if len(pos) > 0 else 100
    out_dir = pos[1] if len(pos) > 1 else "/root/autodl-tmp/fvsyn"

    raw_dir = os.path.join(out_dir, "raw_images")
    ann_dir = os.path.join(out_dir, "annotations")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)

    cfg = json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))
    auth = (cfg["username"], cfg["key"])

    api = KaggleApi()
    api.authenticate()

    # 1. 分页列出文件，收集前 num_ids 个身份的所有文件
    id_re = re.compile(r"/(\d{5})/\d{5}_")
    targets = []
    ids = []
    token = None
    print(f"[1/3] 列出文件，目标 {num_ids} 个身份 ...")
    while True:
        result = api.dataset_list_files(DS, page_token=token, page_size=1000)
        batch = getattr(result, "files", []) or []
        if not batch:
            break
        stop = False
        for f in batch:
            name = f.name if hasattr(f, "name") else str(f)
            m = id_re.search(name)
            if not m:
                continue
            iid = m.group(1)
            if iid not in ids:
                if len(ids) >= num_ids:
                    stop = True
                    break
                ids.append(iid)
            sub = raw_dir if name.lower().endswith(".png") else ann_dir
            targets.append((name, os.path.join(sub, os.path.basename(name))))
        if stop:
            break
        token = getattr(result, "next_page_token", None)
        if not token:
            break

    n_png = sum(1 for n, _ in targets if n.lower().endswith(".png"))
    print(f"    身份 {len(ids)} 个，文件 {len(targets)} 个（PNG {n_png} / XML {len(targets) - n_png}）")
    if not targets:
        print("[错误] 未获取到任何文件")
        return

    # 2. 并发下载（requests + 正确 URL 格式 + 限流退避重试）
    def download(item):
        name, path = item
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return True, 200
        return download_file(_file_url(BASE, name), path, auth)

    print("[2/3] 并发下载图像（3 线程，限流自动重试）...")
    ok = fail = 0
    code_stat = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(download, t) for t in targets]
        for i, fut in enumerate(as_completed(futs), 1):
            good, code = fut.result()
            if good:
                ok += 1
            else:
                fail += 1
                code_stat[code] = code_stat.get(code, 0) + 1
            if i % 200 == 0 or i == len(targets):
                print(f"    进度 {i}/{len(targets)}（成功 {ok} / 失败 {fail}）")

    print(f"图像完成：成功 {ok}，失败 {fail}")
    if code_stat:
        print(f"失败状态码分布：{code_stat}（429=限流 / -1=网络异常）")

    # 3. XML 标注（官方放在 Part II 数据集；先探测路径布局再批量下载）
    if skip_ann:
        print("已跳过 XML 标注下载（--no_ann）")
    else:
        ann_samples = []
        for name, _ in targets:
            if not name.lower().endswith(".png"):
                continue
            m = id_re.search(name)
            if m:
                stem = os.path.basename(name)[:-4]
                ann_samples.append((m.group(1), stem + ".xml"))
        if ann_samples:
            print(f"[3/3] 探测并下载 XML 标注（Part II 数据集，目标 {len(ann_samples)} 份）...")
            pattern = probe_annotation_pattern(auth, ann_samples)
            if pattern is None:
                print("    [警告] 未探测到 XML 标注路径，可继续走身份分类路线（resnet）。")
                print("    若需 MTCNN 专利路线：请手动查看 kaggle.com/datasets/evanwang98/fingerveinsyn-5m-part")
                print("    的目录结构，把实际路径补进本脚本 ANN_PATTERNS 后重跑。")
            else:
                print(f"    命中标注路径模式: {pattern}")
                ann_targets = [(pattern.format(id=iid, name=xn), os.path.join(ann_dir, xn))
                               for iid, xn in ann_samples]

                def download_ann(item):
                    rel, path = item
                    if os.path.exists(path) and os.path.getsize(path) > 0:
                        return True, 200
                    return download_file(_file_url(BASE_PART, rel), path, auth)

                ok_ann = fail_ann = 0
                with ThreadPoolExecutor(max_workers=3) as ex:
                    futs = [ex.submit(download_ann, t) for t in ann_targets]
                    for i, fut in enumerate(as_completed(futs), 1):
                        good, _ = fut.result()
                        ok_ann += 1 if good else 0
                        fail_ann += 0 if good else 1
                        if i % 500 == 0 or i == len(ann_targets):
                            print(f"    XML 进度 {i}/{len(ann_targets)}（成功 {ok_ann} / 失败 {fail_ann}）")
                print(f"XML 标注完成：成功 {ok_ann}，失败 {fail_ann}")
                if ok_ann == 0:
                    print("    [警告] 未下载到任何 XML，可退回身份分类路线（resnet）")

    print(f"数据目录：{out_dir}（raw_images/ + annotations/）")


if __name__ == "__main__":
    main()
