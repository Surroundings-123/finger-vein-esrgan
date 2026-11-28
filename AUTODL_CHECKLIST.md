# AutoDL 完整操作清单

从租机到训练结果，按阶段一步步照做即可。

---

## 阶段 0：租机 + 选镜像

1. 租一台 **RTX 4090 24GB**，确认 **空闲GPU ≥ 1**（空闲 0/8 的机型租不了）
2. 镜像下拉选：**PyTorch 2.x + Python 3.11 + CUDA 12.x**（基础镜像即可，自带 Miniconda）
3. 数据盘 50GB 够用（下子集），直接「创建并开机」

---

## 阶段 1：上传代码到 AutoDL

```bash
# 方式A：本地打包上传（AutoDL 控制台右上角「上传」，传 zip 后解压）
# 本地先打 zip（PowerShell）：
#   Compress-Archive -Path .\* -DestinationPath project.zip
# 上传后：
cd /root/autodl-tmp && unzip project.zip -d project

# 方式B：若代码已推 GitHub/Gitee
git clone <你的仓库地址> /root/autodl-tmp/project
```

---

## 阶段 2：环境配置 + Kaggle 认证

```bash
cd /root/autodl-tmp/project
bash setup_autodl.sh        # 检查 CUDA → 装依赖（numpy<2/opencv<5/sklearn/tqdm/kaggle）→ 建目录 → 验证模型可导入
```

> **Kaggle 认证必须手动配**：`download_fvsyn_subset.py` 读 `~/.kaggle/kaggle.json`（username + key），
> 不是 setup_autodl.sh 写的 access_token：
>
> ```bash
> mkdir -p ~/.kaggle
> cat > ~/.kaggle/kaggle.json << 'EOF'
> {"username":"surroundings","key":"<你的Kaggle API Key>"}
> EOF
> chmod 600 ~/.kaggle/kaggle.json
> ```

---

## 阶段 3：下载数据（子集 + XML 标注，注意磁盘上限）

```bash
unset http_proxy https_proxy all_proxy        # 关代理，Kaggle 走直连
python download_fvsyn_subset.py 100 /root/autodl-tmp/fvsyn
```

- 脚本只下前 100 个身份（10000 张 PNG），并自动从 Part II 数据集探测下载 XML 标注。
- 下载前先 `df -h` 看空间。出现「[警告] 未探测到 XML 标注路径」时只能走路线 B（身份分类）。

---

## 阶段 4：数据预处理（manifest + landmarks）

```bash
cd /root/autodl-tmp/project
python prepare_fingerveinsyn.py --root /root/autodl-tmp/fvsyn \
    --out_csv manifest_fvsyn.csv --landmark_dir /root/autodl-tmp/fvsyn/landmarks
```

- 有 XML → 打印 `每份 4 个关键点`，生成 `landmarks/*.npy`，可走路线 A（专利 MTCNN）。
- 无 XML → 打印「仅身份分类路线」，走路线 B（ResNet18）。

---

## 阶段 5：训练（专利1 + 专利2）

```bash
# ===== 专利1 路线A（推荐）：MTCNN 特征点 + 相对位置比对 =====
python train_vein.py --manifest manifest_fvsyn.csv --model mtcnn \
    --landmark_dir /root/autodl-tmp/fvsyn/landmarks --num_landmarks 4 --fc_hidden 128 \
    --use_enhance --epochs 30 --batch_size 64 --size 150,300 \
    --eval_identify --eval_invariance --num_workers 4 --out_dir checkpoints_vein

# ===== 专利1 路线B（无 XML 时）：ResNet18 身份分类 =====
python train_vein.py --manifest manifest_fvsyn.csv --epochs 30 --batch_size 64 \
    --use_enhance --size 150,300 --eval_invariance --num_workers 4 --out_dir checkpoints_vein

# ===== 专利2：视频超分（ESRGAN，先备 VGG19 权重） =====
mkdir -p ~/.cache/torch/hub/checkpoints
wget https://download.pytorch.org/models/vgg19-dcbb9e9d.pth \
    -O ~/.cache/torch/hub/checkpoints/vgg19-dcbb9e9d.pth

python train_esrgan.py --hr_dir /root/autodl-tmp/fvsyn/raw_images \
    --epochs 50 --batch_size 16 --patch_size 128 --scale 4 --gan_warmup 5 \
    --num_workers 4 --out_dir checkpoints_esrgan

# 关键帧修复 + 帧分组推理
python video_sr_pipeline.py --input ./frames \
    --ckpt checkpoints_esrgan/generator_epoch50.pth --scale 4
```

> 4090 显存 24GB，`--batch_size` 可以开到 8~16。感知损失（VGG19）是专利修复效果的关键，
> 正式训练必须启用；权重也可放任意路径后用 `--vgg19_weight <路径>` 指定。

---

## 阶段 6：下载结果回本地

```bash
# 训练完后，把权重和日志打包下载（AutoDL 控制台文件列表可右键下载）
cd /root/autodl-tmp/project
tar -czf results.tar.gz checkpoints_vein checkpoints_esrgan manifest_fvsyn.csv
```

---

## 关键提醒

| 项 | 要点 |
|---|---|
| 磁盘 | 80GB 上限，只下子集，定期 `df -h` 检查 |
| 计费 | ¥2.18/时，训练完记得**关机**（关机不扣 GPU 费，只扣少量存储费） |
| 镜像 | 没选框架前不能开机 |
| 路径 | Linux 路径 `/root/autodl-tmp/...`，和本地 `C:\...` 不同 |
| Kaggle 认证 | 手动写 `~/.kaggle/kaggle.json`（username + key），别依赖 setup_autodl.sh |
| VGG19 权重 | ESRGAN 正式训练前先下载（阶段 5），感知损失是专利关键 |
