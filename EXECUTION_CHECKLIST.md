# 术视智联 —— 分步执行清单（含具体命令）

> 目标：眼镜不在手边期间，先把「5 个专利模型 + 中转服务器 + 竞赛材料」全部推进到位，眼镜一到即可接入。
> 敏感凭证（Kaggle key）见 [HANDOFF.md](./HANDOFF.md)，**不要复制进本文件或 commit**。

---

## 阶段一：算法复现（完全不依赖眼镜）

### 1. 租 AutoDL 重跑已复现的 2 个专利

旧实例已释放，结果需重新生成。完整命令见 [AUTODL_FULL_GUIDE.md](./AUTODL_FULL_GUIDE.md)，此处只列顺序。

- [ ] 租 **RTX 4090 24GB**，镜像选 PyTorch 2.x + Python 3.x + CUDA 12.x，数据盘 50GB
- [ ] 克隆代码 + 装依赖

```bash
cd /root/autodl-tmp
source /etc/network_turbo
git clone https://github.com/Surroundings-123/finger-vein-esrgan.git
cd finger-vein-esrgan
pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple/
pip install "numpy<2" "opencv-python<5" scikit-learn tqdm matplotlib scipy kaggle -i https://pypi.tuna.tsinghua.edu.cn/simple/
python -c "import torch, cv2, numpy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__)"
```

- [ ] 配 Kaggle 认证（`~/.kaggle/kaggle.json`，username `surroundings` + key，见 HANDOFF.md）

```bash
mkdir -p ~/.kaggle
cat > ~/.kaggle/kaggle.json << 'EOF'
{"username":"surroundings","key":"<从 HANDOFF.md 复制>"}
EOF
chmod 600 ~/.kaggle/kaggle.json
```

- [ ] 下载数据（PNG + XML 标注）+ 生成 manifest/landmarks

```bash
cd /root/autodl-tmp/finger-vein-esrgan
unset http_proxy https_proxy all_proxy
python download_fvsyn_subset.py 100 /root/autodl-tmp/fvsyn
python prepare_fingerveinsyn.py --root /root/autodl-tmp/fvsyn \
  --out_csv manifest_fvsyn.csv --landmark_dir /root/autodl-tmp/fvsyn/landmarks
```

> 下载脚本会自动从 Kaggle Part II 数据集探测并下载 XML 标注（4 个关节腔关键点）。
> 若提示「未探测到 XML 标注路径」，静脉识别只能走路线 B（ResNet18 分类）。

- [ ] 专利4 静脉识别训练（30 epoch）

```bash
# 路线A（推荐，专利忠实路线；需上一步产出 landmarks）
python train_vein.py --manifest manifest_fvsyn.csv --model mtcnn \
  --landmark_dir /root/autodl-tmp/fvsyn/landmarks --num_landmarks 4 --fc_hidden 128 \
  --use_enhance --epochs 30 --batch_size 64 --size 150,300 \
  --eval_identify --eval_invariance --num_workers 4 --out_dir checkpoints_vein

# 路线B（无 XML 标注时的简化基线）
python train_vein.py --manifest manifest_fvsyn.csv --epochs 30 --batch_size 64 \
  --use_enhance --size 150,300 --eval_invariance --num_workers 4 --out_dir checkpoints_vein
```

- [ ] 专利1 视频超分训练（50 epoch，先备 VGG19 权重）

```bash
mkdir -p ~/.cache/torch/hub/checkpoints
wget https://download.pytorch.org/models/vgg19-dcbb9e9d.pth \
  -O ~/.cache/torch/hub/checkpoints/vgg19-dcbb9e9d.pth

python train_esrgan.py --hr_dir /root/autodl-tmp/fvsyn/raw_images --epochs 50 \
  --batch_size 16 --patch_size 128 --scale 4 --gan_warmup 5 \
  --num_workers 4 --out_dir checkpoints_esrgan
```

- [ ] 关键帧修复 + 帧分组采样流水线

```bash
mkdir -p /root/autodl-tmp/fvsyn/frames_seq
cp /root/autodl-tmp/fvsyn/raw_images/10001_*.png /root/autodl-tmp/fvsyn/frames_seq/
python video_sr_pipeline.py --input /root/autodl-tmp/fvsyn/frames_seq \
  --ckpt checkpoints_esrgan/generator_epoch50.pth --scale 4 --diff_thresh 30 \
  --group_size 16 --out_dir sr_output
```

- [ ] 打包下载 + 关机

```bash
cd /root/autodl-tmp/finger-vein-esrgan
tar -czf results.tar.gz checkpoints_vein checkpoints_esrgan sr_output manifest_fvsyn.csv
# AutoDL 控制台下载 results.tar.gz → 关机
```

### 2. 复现剩余 3 个专利（0 进度，最耗时）

| 专利 | 专利号 | 难点 | 数据集建议 |
|---|---|---|---|
| 阴道管协同分割 | ZL202411915390.5 | 数据难找 | 需自建/找合作方 |
| 多模态鼻咽癌图像分割 | ZL202210817199.1 | 注意力+GCN 复现 | 公开 MRI/CT（如 StructSeg/公开鼻咽癌集）|
| 眼部遮挡检测 | ZL201910343779.x | 需理解算法 | 公开人脸遮挡/眼状态集 |

每项通用做法：

- [ ] 读专利权利要求书 → 抽出网络结构 + 损失 + 数据增强
- [ ] 确认是否有公开数据集；没有则评估「仅做算法框架可演示」降级方案
- [ ] 在 `models/` 下新建对应网络文件，仿照 `models/esrgan.py` 的写法
- [ ] 写 `train_xxx.py`，复用 `train_vein.py` 的数据加载骨架
- [ ] 本地用小样本冒烟测试（`--epochs 2`）→ AutoDL 正式训练

> 竞赛演示优先级：静脉识别 + 视频超分（已复现，是"看得清、认得准"核心）可先上；其余 3 个作为"5 项专利全覆盖"加分项，时间不够可只做框架演示。

### 3. 封装推理服务（FastAPI，现在就能做）

- [ ] 新建 `serve/` 目录，把每个模型包成 `输入图 → 输出结果` 接口

```bash
pip install fastapi uvicorn pillow numpy opencv-python
```

```python
# serve/app.py 骨架
from fastapi import FastAPI, UploadFile, File
import cv2, numpy as np

app = FastAPI()

@app.post("/infer/vein")
async def infer_vein(file: UploadFile = File(...)):
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    # 调静脉识别模型
    return {"identity": "xxx", "score": 0.99}
```

- [ ] 启动验证

```bash
uvicorn serve.app:app --host 0.0.0.0 --port 8000
# 测试：curl -F "file=@test.png" http://localhost:8000/infer/vein
```

---

## 阶段二：中转服务器（不依赖眼镜）

### 4. 租公网服务器 + 部署 MediaMTX

> 不要用 AutoDL（端口映射，RTMP/WebRTC 难搞），租一台有公网 IP 的轻量云/VPS。

- [ ] 租轻量服务器（2C2G 即可，公网 IP）
- [ ] 放行端口：`1935`(RTMP) `8554`(RTSP) `8889`(WebRTC/WHIP) `8000`(推理 API)
- [ ] 下载运行 MediaMTX（单二进制，零依赖）

```bash
wget https://github.com/bluenviron/mediamtx/releases/latest/download/mediamtx_linux_amd64.tar.gz
tar xzf mediamtx_linux_amd64.tar.gz
./mediamtx            # 前台运行；生产用 nohup 或 systemd
```

- [ ] （可选）后台常驻

```bash
nohup ./mediamtx > mediamtx.log 2>&1 &
```

### 5. 本地视频模拟「推流 → 拉流」全链路测试

- [ ] 服务器上装 ffmpeg，用本地视频模拟眼镜推流

```bash
ffmpeg -re -stream_loop -1 -i test.mp4 -c:v libx264 -preset veryfast -tune zerolatency -f flv rtmp://localhost:1935/surgery
```

- [ ] 拉流验证（模型端要走的路径）

```bash
ffmpeg -i rtsp://localhost:8554/surgery -frames:v 1 test.jpg   # 能抽到帧即成功
# 或 WebRTC：浏览器打开 http://<服务器IP>:8889/surgery 播放
```

- [ ] 打通「中转 → 推理」：写一个 `serve/stream_consumer.py`，从 RTSP 拉流 → 逐帧喂模型 → 输出标注结果

```python
import cv2
cap = cv2.VideoCapture("rtsp://localhost:8554/surgery")
while True:
    ok, frame = cap.read()
    if not ok: break
    # 调模型推理，输出标注帧
```

---

## 阶段三：回传方案提前排队（最慢，先发）

### 6. 申请 Rokid AR Platform SDK

- [ ] 发邮件给 `Glasses.BD@rokid.com`，说明用途（手术教学/远程协作 + AR 标注回显），申请 SDK + 文档 + 权限
- [ ] 同步查 [Rokid AR Platform 文档](https://developerdoc.rokid.com/sdk?lang=zh)，确认支持「实时音视频推流 + 自定义指令」
- [ ] 若拿不到 SDK，确定降级方案：结果叠加显示在**手机/外接屏**（竞赛演示够用）

---

## 阶段四：竞赛交付物（不依赖眼镜）

### 7. 成果图片（报名表硬性要求，现为空）

- [ ] 产品照片（等眼镜到，或先用官方产品图）
- [ ] **技术原理概念图**（可先让 AI 画，见阶段四第 8 项）
- [ ] 主要专利文件截图（5 个专利授权证书/首页截图）

### 8. PPT / 展板 / 演示脚本

- [ ] 写演示脚本：第一视角采集 → 超分增强 → 分割/静脉识别 → AR 标注（先写稿，等眼镜补实拍）
- [ ] 展板文案：痛点 → 方案（端-边-云）→ 5 项专利 → 应用场景
- [ ] 路演 PPT（进入前 8 才需要，但可提前准备）

---

## 建议执行顺序（依赖关系）

1. **阶段一 · 第 1 步**：租机重跑（有现成指南，最快出结果）
2. **阶段三 · 第 6 步**：发 SDK 申请（最慢，先排队）
3. **阶段二 · 第 4~5 步**：租服务器 + MediaMTX（与第 1 步并行）
4. **阶段一 · 第 3 步**：封装推理服务（有模型权重后即可做）
5. **阶段一 · 第 2 步**：复现剩余 3 专利（最耗时，穿插做）
6. **阶段四 · 第 7~8 步**：竞赛材料（空隙做）
