# AutoDL 完整训练指南（五个专利：静脉识别 / 视频超分 / 眼部遮挡 / 鼻咽癌分割 / 阴道管分割）

> 权威版，适用于全新 RTX 4090 从零跑通五个专利。
> 代码仓库：https://github.com/Surroundings-123/finger-vein-esrgan.git

---

## 〇、租新机前：必须保存的东西（先做，否则会丢）

### 1. Kaggle 认证（最关键，唯一凭证）

数据下载靠 `~/.kaggle/kaggle.json`（username + key）。旧机器释放后会丢失，**关机前先备份**：

```bash
cat ~/.kaggle/kaggle.json
```

把输出内容（形如 `{"username":"surroundings","key":"xxxxx"}`）保存到本地记事本/文件。

> 若已无法登旧机器：Kaggle 网页 → Settings → API → Create New API Token，重新下载 kaggle.json。

### 2. 训练结果

`results.tar.gz`（含 checkpoints_vein/best.pth、checkpoints_esrgan/generator_epoch50.pth、sr_output、manifest_fvsyn.csv）在 AutoDL 控制台「下载」到本地即可。

### 3. 代码（已在 GitHub，无需手动保存）

仓库 `Surroundings-123/finger-vein-esrgan` 已包含全部代码（train_vein.py / train_esrgan.py / video_sr_pipeline.py / models/ / 下载脚本 / prepare 脚本）。新机器 `git clone` 即可。

### 可重新生成（无需保存）

- 静脉图数据（10000 张）：用 `download_fvsyn_subset.py` 重新下载
- 依赖环境：重新安装

---

## 一、租机

- 机型 **RTX 4090 24GB**，确认「空闲 GPU ≥ 1」
- 镜像 **PyTorch 2.x + Python 3.x + CUDA 12.x**（自带 Miniconda + torch）
- 数据盘 50GB 够用

---

## 二、克隆代码 + 装依赖

```bash
cd /root/autodl-tmp
source /etc/network_turbo                      # 加速 GitHub
git clone https://github.com/Surroundings-123/finger-vein-esrgan.git
cd finger-vein-esrgan

pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple/
pip install "numpy<2" "opencv-python<5" scikit-learn tqdm matplotlib scipy kaggle -i https://pypi.tuna.tsinghua.edu.cn/simple/

python -c "import torch, cv2, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__)"
```

> `numpy<2` 是关键，否则破坏 torch 桥接。

---

## 三、配置 Kaggle 认证

```bash
mkdir -p ~/.kaggle
cat > ~/.kaggle/kaggle.json << 'EOF'
{"username":"surroundings","key":"<你的Kaggle API Key>"}
EOF
chmod 600 ~/.kaggle/kaggle.json
```

`<你的Kaggle API Key>` 用「〇-1」备份的值填入。

> 注意：`download_fvsyn_subset.py` 读的是 `kaggle.json`（username + key），不是 access_token。`setup_autodl.sh` 里写的是 access_token 方式，与下载脚本不匹配，请用上面的手动方式。

---

## 四、专利1 静脉识别（ZL201910620017.X）

### 4.1 下载数据（100 身份 / 10000 张 + XML 标注）

```bash
cd /root/autodl-tmp/finger-vein-esrgan
unset http_proxy https_proxy all_proxy        # 关代理，Kaggle 走直连
python download_fvsyn_subset.py 100 /root/autodl-tmp/fvsyn
```

产物：

- `/root/autodl-tmp/fvsyn/raw_images/`（10000 张 600×300 灰度 PNG）
- `/root/autodl-tmp/fvsyn/annotations/`（XML 标注：bbox + 4 个关节腔关键点）

> 脚本会自动从官方标注库 `fingerveinsyn-5m-part`（Part II）数据集探测并下载 XML。
> 若出现「[警告] 未探测到 XML 标注路径」，说明官方标注布局有变，此时只能走路线 B（身份分类）。
> 跳过标注下载可加 `--no_ann`。

### 4.2 生成 manifest + landmark 标注

```bash
python prepare_fingerveinsyn.py \
    --root /root/autodl-tmp/fvsyn \
    --out_csv manifest_fvsyn.csv \
    --landmark_dir /root/autodl-tmp/fvsyn/landmarks
```

- 有 XML 标注 → 打印 `图片 10000 / 标注 10000 / 身份 100 / 每份 4 个关键点`，
  生成 `landmarks/*.npy`（= 4 bbox + 4×2 关键点，归一化），可走路线 A（专利 MTCNN）。
- 无 XML 标注 → 打印 `图片 10000 / 身份 100（无 landmark 标注，仅身份分类路线）`，
  只能走路线 B（ResNet18 分类）。

### 4.3 训练

**路线 A（推荐，专利忠实路线）：MTCNN 特征点 + 相对位置比对**（需 4.2 产出 landmarks）

```bash
python train_vein.py \
    --manifest manifest_fvsyn.csv \
    --model mtcnn \
    --landmark_dir /root/autodl-tmp/fvsyn/landmarks \
    --num_landmarks 4 \
    --fc_hidden 128 \
    --use_enhance \
    --epochs 30 \
    --batch_size 64 \
    --size 150,300 \
    --eval_identify \
    --eval_invariance \
    --num_workers 4 \
    --out_dir checkpoints_vein
```

参数：`--model mtcnn` = 专利 IRCNN→MTCNN(P/R/O 三级)→相对位置比对路线；`--num_landmarks 4` 对应 XML 的 4 个关节腔关键点；`--fc_hidden 128` 为 FC 隐藏维度（专利字面值 4096，万张级数据建议 128 防过拟合，也可改回 4096）；`--eval_identify` = gallery/probe 分离 Rank-1 身份识别评测；`--eval_invariance` = 尺度旋转不变性评测。

**路线 B（简化基线）：ResNet18 身份分类**（无 XML 标注时用）

```bash
python train_vein.py \
    --manifest manifest_fvsyn.csv \
    --epochs 30 \
    --batch_size 64 \
    --use_enhance \
    --size 150,300 \
    --eval_invariance \
    --num_workers 4 \
    --out_dir checkpoints_vein
```

参数：`--use_enhance` 启用 IRCNN 前端；`--size 150,300` 是 (H,W)；`--eval_invariance` 训练后验证尺度旋转不变性；**不传 `--landmark_dir`**。

### 4.4 预期结果

路线 A（MTCNN）：

```
训练完成，最佳验证损失 0.0xxx，权重保存在 checkpoints_vein/best.pth
==== 身份识别（gallery/probe 分离 Rank-1）====
  Rank-1 识别率 0.9xxx
==== 尺度旋转不变性验证（MTCNN 路线 Rank-1）====
  原图               Rank-1 0.9xxx
  旋转+15°           Rank-1 0.9xxx
  缩放0.8            Rank-1 0.9xxx
  ...
```

路线 B（ResNet18）：

```
训练完成，最佳验证准确率 1.0000，权重保存在 checkpoints_vein/best.pth

==== 尺度旋转不变性验证 ====
  原图               准确率 1.0000
  旋转+15°           准确率 0.9955
  缩放0.8            准确率 0.9980
  缩放1.2            准确率 0.9975
  ...
```

---

## 五、专利2 视频超分（ZL201910707218.3）

### 5.0 准备 VGG19 权重（正式训练必需）

专利的 ESRGAN 感知损失基于 VGG19（权利要求 2）。正式训练必须启用感知损失，建议提前下好权重，避免 AutoDL 上 torch hub 联网下载失败：

```bash
mkdir -p ~/.cache/torch/hub/checkpoints
wget https://download.pytorch.org/models/vgg19-dcbb9e9d.pth \
    -O ~/.cache/torch/hub/checkpoints/vgg19-dcbb9e9d.pth
```

> wget 失败时：本地浏览器下载后传到 AutoDL 同一路径，或训练时用 `--vgg19_weight <权重路径>` 指定任意位置。

### 5.1 训练 ESRGAN（RRDBNet）

```bash
cd /root/autodl-tmp/finger-vein-esrgan

python train_esrgan.py \
    --hr_dir /root/autodl-tmp/fvsyn/raw_images \
    --epochs 50 \
    --batch_size 16 \
    --patch_size 128 \
    --scale 4 \
    --gan_warmup 5 \
    --num_workers 4 \
    --out_dir checkpoints_esrgan
```

- `--gan_warmup 5`：前 5 个 epoch 只训像素损失 + 感知损失，之后再开对抗训练，防止 RaGAN 判别器早期饱和。
- 感知损失（VGG19）是专利修复效果的关键，权重来自 5.0 准备的路径或 `--vgg19_weight`。
- 显存不足时 `batch_size` 降到 8。
- 权重产物：`checkpoints_esrgan/generator_epoch50.pth`。

### 5.2 关键帧修复 + 帧分组采样推理

```bash
# 用同一身份 100 张 variation 图模拟「连续视频帧」
mkdir -p /root/autodl-tmp/fvsyn/frames_seq
cp /root/autodl-tmp/fvsyn/raw_images/10001_*.png /root/autodl-tmp/fvsyn/frames_seq/

python video_sr_pipeline.py \
    --input /root/autodl-tmp/fvsyn/frames_seq \
    --ckpt checkpoints_esrgan/generator_epoch50.pth \
    --scale 4 \
    --diff_thresh 30 \
    --group_size 16 \
    --out_dir sr_output
```

预期：`共 100 帧 → 检测到 N 个关键帧 → 帧分组 M 组 → sr_output/key_*.png + groups.txt`。

> `10001` 若不在下载的身份里，换成实际存在的 ID（`ls /root/autodl-tmp/fvsyn/raw_images/ | head` 看开头编号）。

---

## 六、专利3 眼部遮挡检测（ZL201910343779.X）

### 6.1 数据

真实训练需要「人脸图 + 遮挡标签 + 双眼坐标」标注数据（可用自建数据集或公开人脸遮挡数据集）。无真实数据时先用合成数据跑通全流程：

```bash
python data_prepare_eye.py --root /root/autodl-tmp/eye_syn --make_synthetic \
    --out_csv eye_manifest.csv --n_samples 2000
```

### 6.2 训练（S11 注意力定位 + S12 反卷积遮挡分类，多任务联合）

```bash
python train_eye.py --manifest eye_manifest.csv \
    --epochs 30 --batch_size 32 --device cuda \
    --out_dir checkpoints_eye
```

- 损失 = 遮挡分类 CE + 注意力图 MSE + 双眼坐标 MSE（`--w_attn/--w_kp` 调权）。
- 权重产物：`checkpoints_eye/best.pth`。

---

## 七、专利4 鼻咽癌多模态分割（ZL202210817199.1）

### 7.1 数据

真实训练需要鼻咽癌患者 **T1 / T1C / T2 三模态 MRI**（配准后的 3D 体数据 + 肿瘤分割标注）。无真实数据时先用合成体积跑通：

```bash
python data_prepare_npc.py --root /root/autodl-tmp/npc_syn --make_synthetic \
    --out_csv npc_manifest.csv --n_samples 200
```

### 7.2 训练（共享编码器 + 注意力融合 + GloRe 图卷积）

```bash
python train_npc.py --manifest npc_manifest.csv \
    --epochs 100 --batch_size 4 --device cuda \
    --pretrain_epochs 10 \
    --out_dir checkpoints_npc
```

- `--pretrain_epochs 10`：权利要求 4 —— 先用单模态（T1C）预训练共享编码器，再迁移到三模态网络。
- 损失 = Dice + 交叉熵；显存不足时 `--base 8`。
- 权重产物：`checkpoints_npc/best.pth`。

---

## 八、专利5 阴道管协同分割（ZL202411915390.5）

### 8.1 数据

真实训练需要阴道管超声/内窥序列（连续帧 + 病灶标注）。无真实数据时先用合成管状序列跑通：

```bash
python data_prepare_vagina.py --root /root/autodl-tmp/vagina_syn --make_synthetic \
    --out_csv vagina_manifest.csv --n_samples 1000
```

### 8.2 训练（可训练核心：多通道特征 + LSTM 时序 + U-Net）

```bash
python train_vagina.py --manifest vagina_manifest.csv \
    --epochs 30 --batch_size 8 --device cuda \
    --out_dir checkpoints_vagina
```

### 8.3 专利后处理流水线（图割 + 拓扑约束 + 贝塞尔 + 网格细化 + 渲染）

```bash
python demo_inference.py --out_dir demo_output
# 或单独验证后处理流水线（无需权重）：
python vagina_seg_pipeline.py
```

- 权重产物：`checkpoints_vagina/best.pth`；可视化：`demo_output/vagina_mask.png`。

---

## 九、收尾（打包下载 + 关机）

```bash
cd /root/autodl-tmp/finger-vein-esrgan
tar -czf results.tar.gz checkpoints_vein checkpoints_esrgan sr_output \
    checkpoints_eye checkpoints_npc checkpoints_vagina demo_output \
    manifest_fvsyn.csv eye_manifest.csv npc_manifest.csv vagina_manifest.csv
```

- AutoDL 控制台「下载」`results.tar.gz` 到本地。
- 下载完成后点「**关机**」（只扣存储费，不扣 GPU 费）。

---

## 关键提醒

| 项 | 要点 |
|---|---|
| Kaggle 认证 | 关机前先 `cat ~/.kaggle/kaggle.json` 备份 |
| 磁盘 | 只下子集，定期 `df -h` |
| 计费 | ¥2.18/时，训练完关机 |
| 路径 | Linux `/root/autodl-tmp/...` |
| VGG19 权重 | ESRGAN 正式训练前先备好（见 5.0） |
| 静脉数据标注 | XML 在 Kaggle Part II 数据集，下载脚本自动探测 |
