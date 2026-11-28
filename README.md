# 术视智联 · 手术教学智能眼镜 —— 两篇发明专利复现

本项目复现两篇发明专利的算法流程，代码基于 PyTorch 实现，全程中文注释。

| 专利号 | 主题 | 核心路线 |
|---|---|---|
| ZL201910620017.X | 手指静脉识别（尺度旋转不变性） | **IRCNN 增强 → MTCNN 特征点定位 → 身份比对** |
| ZL201910707218.3 | 视频超分辨率 | **ESRGAN(RRDBNet) → 关键帧修复 + 帧分组采样** |

> 专利本身未新造网络结构，创新点在**处理流水线**（静脉的尺度旋转不变性增强；视频的关键帧修复+帧分组采样）。本仓库按此思路完整实现了网络、训练、数据增强、损失函数与推理流水线。

---

## 一、项目结构

```
default/
├── models/                      # 模型定义层（纯网络结构）
│   ├── __init__.py              # 统一导出入口
│   ├── ir_cnn.py                # 【专利1】IRCNN 图像增强
│   ├── mtcnn.py                 # 【专利1】MTCNN 多任务级联（特征点定位，FC 结构忠实专利）
│   ├── vein_mtcnn.py            # 【专利1】IRCNN→MTCNN→相对位置比对 身份识别模型
│   └── esrgan.py                # 【专利2】RRDBNet + VGG 判别器
│
├── data_prepare_fvusm.py        # 【专利1】FV-USM 数据准备（含合成样图 + landmark 生成）
├── download_fvsyn_subset.py     # 【专利1】FingerVeinSyn-5M 子集下载（PNG + XML 标注）
├── prepare_fingerveinsyn.py     # 【专利1】FingerVeinSyn-5M 数据适配（含 landmark）
├── train_vein.py                # 【专利1】静脉识别训练（mtcnn/resnet 双路线）
│
├── train_esrgan.py              # 【专利2】视频超分训练
├── extract_frames.py            # 【专利2】视频抽帧（OpenCV）
└── video_sr_pipeline.py         # 【专利2】关键帧修复+帧分组 推理流水线
```

## 二、每个文件的作用

### 模型层（models/）

| 文件 | 专利 | 作用 | 关键类 |
|---|---|---|---|
| `models/ir_cnn.py` | 专利1 | 7 层扩张卷积增强网络，对低质量静脉图做锐化/增强，作为 MTCNN 前置 | `IRCNN`（扩张因子 1-2-3-4-3-2-1） |
| `models/mtcnn.py` | 专利1 | 三级级联（P12→R24→O48），每级输出分类+边界框+特征点三分支；R/O-Net FC 按专利 4096→4096→维度 | `PNet` / `RNet` / `ONet` / `MTCNN` |
| `models/vein_mtcnn.py` | 专利1 | 专利忠实身份识别：特征点相对 bbox 的位置矩阵 → 与库模板最近邻比对（尺度/平移不变） | `VeinMTCNN` / `landmark_relative_matrix` / `build_templates` / `match_identity` |
| `models/esrgan.py` | 专利2 | 超分生成器（23 个 RRDB 块，4×放大）+ VGG-128 风格判别器 | `RRDBNet` / `VGGStyleDiscriminator` |
| `models/__init__.py` | 共用 | 导出所有类，`from models import IRCNN, MTCNN, RRDBNet` | — |

### 数据准备层（专利1）

| 文件 | 作用 | 关键函数 |
|---|---|---|
| `data_prepare_fvusm.py` | FV-USM 数据扫描 / 按被试划分 / `VeinDataset` 数据类；`--make_synthetic` 生成合成静脉图（无需真实数据即可跑通） | `scan_dataset` / `split_by_subject` / `VeinDataset` |
| `prepare_fingerveinsyn.py` | 解析 FingerVeinSyn-5M 图片 + XML，提取身份 + 4 个关节腔 landmark，生成 `manifest.csv` + `landmarks/*.npy` | `parse_annotation` |

### 训练/推理层

| 文件 | 专利 | 作用 |
|---|---|---|
| `train_vein.py` | 专利1 | 双路线：`--model mtcnn`（专利忠实：特征点回归 + 相对位置 Rank-1 比对 + 不变性评测）/ `--model resnet`（简化基线：IRCNN(可选)→ResNet18→分类头） |
| `train_esrgan.py` | 专利2 | ESRGAN 训练：RRDBNet + 判别器，损失 = L1 + VGG19 感知 + RaGAN；`--vgg19_weight` 离线权重、`--gan_warmup` 判别器预热 |
| `video_sr_pipeline.py` | 专利2 | 视频超分流水线：抽帧 → 关键帧检测 → 关键帧 4×修复 → 帧分组采样 |

---

## 三、环境要求

- Python 3.11 + PyTorch 2.x（CUDA）
- 依赖：`torchvision`、`numpy`、`opencv-python`、`matplotlib`、`tqdm`、`scikit-learn`、`scipy`

```bash
pip install "numpy<2" "opencv-python<5" scikit-learn tqdm matplotlib scipy kaggle -i https://pypi.tuna.tsinghua.edu.cn/simple/
```

> 本地 Windows 环境是独立 Python 3.11（非 conda 管理），位于 `C:\Users\hj\.conda\envs\patent`。本地用 `& $PY` 全路径调用、用 `& $PY -m pip` 装依赖，不走 conda。

---

## 四、本地训练

### 4.1 冒烟测试（快速验证能跑通，几分钟）

```powershell
$PY = "C:\Users\hj\.conda\envs\patent\python.exe"

# 专利1：静脉识别（合成数据 + landmark 标注）
& $PY data_prepare_fvusm.py --root .\fvusm_syn --make_synthetic --out_csv manifest.csv `
    --landmark_dir .\fvusm_syn_landmarks --num_landmarks 55

# 专利忠实路线（MTCNN 特征点 + 相对位置比对）
& $PY train_vein.py --manifest manifest.csv --model mtcnn `
    --landmark_dir .\fvusm_syn_landmarks --num_landmarks 55 --fc_hidden 128 `
    --epochs 2 --eval_identify --eval_invariance

# 简化基线路线（ResNet18 分类）
& $PY train_vein.py --manifest manifest.csv --epochs 2 --use_enhance --aug_rotation 30 --eval_invariance

# 专利2：视频超分（先抽帧，用 OpenCV 无需 ffmpeg）
& $PY extract_frames.py video.mp4 --out_dir frames
& $PY train_esrgan.py --hr_dir .\frames --epochs 2 --batch_size 4 --no_perceptual
& $PY video_sr_pipeline.py --input .\frames --ckpt checkpoints_esrgan\generator_epoch2.pth
```

### 4.2 完整本地训练命令（正式训练，直接复制）

```powershell
$PY = "C:\Users\hj\.conda\envs\patent\python.exe"
cd C:\Users\hj\Documents\Trae-CN\default

# ========== 专利1：静脉识别（尺度旋转不变性） ==========
# 1) 生成合成数据 + landmark 标注（换真实数据时去掉 --make_synthetic、--root 指向解压目录）
& $PY data_prepare_fvusm.py --root .\fvusm_syn --make_synthetic --out_csv manifest.csv `
    --landmark_dir .\fvusm_syn_landmarks --num_landmarks 55

# 2a) 专利忠实路线（推荐）：MTCNN 特征点 + 相对位置比对，30 epoch
& $PY train_vein.py --manifest manifest.csv --model mtcnn `
    --landmark_dir .\fvusm_syn_landmarks --num_landmarks 55 --fc_hidden 128 `
    --use_enhance --epochs 30 --eval_identify --eval_invariance

# 2b) 简化基线路线：ResNet18 身份分类（旋转±30° + 缩放0.8~1.2 + 训练后不变性验证）
& $PY train_vein.py --manifest manifest.csv --epochs 30 --use_enhance `
    --aug_rotation 30 --scale_min 0.8 --scale_max 1.2 --eval_invariance

# ========== 专利2：视频超分（ESRGAN） ==========
# 1) 抽帧（用 OpenCV，无需 ffmpeg）
& $PY extract_frames.py video.mp4 --out_dir frames

# 2) 完整训练 50 epoch（正式训练必须启用感知损失，需先备好 VGG19 权重：
#    下载 https://download.pytorch.org/models/vgg19-dcbb9e9d.pth
#    放到 C:\Users\hj\.cache\torch\hub\checkpoints\，或用 --vgg19_weight 指定）
& $PY train_esrgan.py --hr_dir .\frames --epochs 50 --batch_size 4 --gan_warmup 5

# 3) 关键帧修复 + 帧分组流水线
& $PY video_sr_pipeline.py --input .\frames --ckpt checkpoints_esrgan\generator_epoch50.pth
```

### 静脉训练关键参数

| 参数 | 含义 | 默认 |
|---|---|---|
| `--model` | 路线：`mtcnn` 专利忠实路线 / `resnet` 简化基线 | resnet |
| `--fc_hidden` | MTCNN FC 隐藏维度（专利字面 4096；小数据建议 128/256 防过拟合） | 4096 |
| `--eval_identify` | MTCNN 路线：gallery/probe 分离 Rank-1 身份识别评测 | 关 |
| `--use_enhance` | 启用 IRCNN 增强前端 | 关 |
| `--aug_rotation` | 随机旋转 ±N 度（尺度旋转不变性核心） | 15 |
| `--scale_min/max` | 随机缩放范围 | 0.8 / 1.2 |
| `--eval_invariance` | 训练后自动在旋转/缩放测试集验证不变性（两条路线均支持） | 关 |
| `--landmark_dir` | landmark/bbox 标注目录（MTCNN 路线必填） | 无 |
| `--num_landmarks` | landmark 点数（合成数据 55；FingerVeinSyn-5M XML 用 4） | 55 |
| `--size` | 图像缩放目标 (H,W) | 300,100 |

### 超分训练关键参数

| 参数 | 含义 | 默认 |
|---|---|---|
| `--hr_dir` | HR 图像/帧目录（必填） | — |
| `--scale` | 放大倍数 | 4 |
| `--vgg19_weight` | 指定 VGG19 权重路径（离线加载，正式训练必备） | 无（自动找缓存） |
| `--gan_warmup` | 前 N epoch 只训像素+感知损失，再开对抗（防判别器早期饱和） | 5 |
| `--no_perceptual` | 关闭 VGG19 感知损失（仅冒烟用；正式训练必须开感知） | 关 |
| `--no_gan` | 只训生成器，不启用对抗 | 关 |
| `--w_l1/w_perceptual/w_gan` | 三部分损失权重 | 1.0 / 1.0 / 0.1 |

---

## 五、AutoDL（4090）完整训练

代码零改动直接上传，仅路径/调用方式不同（Linux 用 `python`，Windows 用 `& $PY`）。
完整步骤见 [AUTODL_FULL_GUIDE.md](./AUTODL_FULL_GUIDE.md)，核心命令：

```bash
# 1. 下载子集（100 身份 / 10000 张 PNG，自动从 Part II 探测下载 XML 标注）
unset http_proxy https_proxy all_proxy
python download_fvsyn_subset.py 100 /root/autodl-tmp/fvsyn
python prepare_fingerveinsyn.py --root /root/autodl-tmp/fvsyn \
    --out_csv manifest_fvsyn.csv --landmark_dir /root/autodl-tmp/fvsyn/landmarks

# 2. 专利1 路线A（专利忠实）：MTCNN 特征点 + 相对位置比对
python train_vein.py --manifest manifest_fvsyn.csv --model mtcnn \
    --landmark_dir /root/autodl-tmp/fvsyn/landmarks --num_landmarks 4 --fc_hidden 128 \
    --use_enhance --epochs 30 --batch_size 64 --size 150,300 \
    --eval_identify --eval_invariance --num_workers 4 --out_dir checkpoints_vein

# 3. 专利2：完整 ESRGAN（先备 VGG19 权重，正式训练必须开感知损失）
mkdir -p ~/.cache/torch/hub/checkpoints
wget https://download.pytorch.org/models/vgg19-dcbb9e9d.pth \
    -O ~/.cache/torch/hub/checkpoints/vgg19-dcbb9e9d.pth
python train_esrgan.py --hr_dir /root/autodl-tmp/fvsyn/raw_images --epochs 50 \
    --batch_size 16 --patch_size 128 --scale 4 --gan_warmup 5 --num_workers 4
python video_sr_pipeline.py --input ./frames --ckpt checkpoints_esrgan/generator_epoch50.pth
```

---

## 六、数据集说明

| 数据集 | 获取方式 | 说明 |
|---|---|---|
| **FV-USM** | 官网 drfendi.com 下载 + 发邮件 `fendi75@gmail.com`（标题 `FV-USM Database`）索要解压密码 | 123 人 / 492 手指 / 5904 张 ROI，300×100 |
| **FingerVeinSyn-5M** | Kaggle：`evanwang98/fingerveinsyn-5m`（图像）+ `fingerveinsyn-5m-part`（XML 标注） | 5 万身份 × 100 张，600×300；XML 含 bbox + 4 个关节腔关键点；`download_fvsyn_subset.py` 下载子集 |
| 合成数据 | `data_prepare_fvusm.py --make_synthetic` | 无需下载，本地即时生成（可带 `--landmark_dir` 生成 landmark 标注），用于冒烟测试 |

---

## 七、已验证结果（RTX 5060 / CUDA）

| 任务 | 结果 |
|---|---|
| 静脉识别（合成，30 epoch） | 最佳验证准确率 **99.17%** |
| 尺度旋转不变性验证 | 原图 99.2% / 旋转±15°、±30° **100%** / 旋转±45° 97.1% / 缩放0.8 **100%** / 缩放1.2 97.5% / 旋转30°+缩放1.2 **100%** |
| 静脉 专利 MTCNN 路线（合成冒烟） | 训练 → Rank-1 身份识别 → 7 种旋转/缩放扰动不变性评测，端到端跑通 |
| 静脉 landmark 多任务（FingerVeinSyn 示例） | IRCNN + landmark/bbox + 分类，loss 正常收敛 |
| ESRGAN 训练 | L1 0.145 → 0.052（2 epoch 冒烟；完整训练更久收敛更好）；gan_warmup 预热生效 |
| 关键帧修复流水线 | 64 帧 → 检测 58 关键帧 → 4×修复 → 4 组分组，全流程跑通 |
