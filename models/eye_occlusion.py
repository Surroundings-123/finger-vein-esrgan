"""眼部遮挡检测网络（专利 ZL201910343779.X / CN110084191B 复现）

专利三步流程：
  S10 人脸+眼睛定位 —— MTCNN（P-Net + R-Net，见 models/mtcnn.py，P/R-Net 输出
      2 分类 + 4 边界框 + 10 特征点特征图，与权利要求 3 一致；num_landmarks=5
      时即 10 个特征点输出）。本复现中由下方 AttentionLocalizationNet 端到端
      学习眼部定位，MTCNN 前馈结构保留在 mtcnn.py 中供真实人脸检测前端复用。
  S11 注意力引导的眼部定位（核心创新，双分支）
      - 第二卷积神经网络（深层）：输出"粗糙分割结果图 = 注意力图"，得到眼部大概位置，
        同时产出眼部区域图像的特征图
      - 第一卷积神经网络（浅层）：只关注注意力图给出的大概位置，回归精细眼部坐标，
        不关注图像中其他部分，从而降低学习难度
  S12 遮挡分类（权利要求 1 字面流程）
      1. 根据得到的眼部位置从特征图中获取眼部特征（grid_sample 可微分裁剪）
      2. 对眼部特征进行反卷积处理，得到与原图像大小相同的图像
      3. 滑动步长为预设值的卷积处理，得到图像大小大于原图像的图像
      4. 提取特征得到特征向量，输入预先训练好的分类器，输出眼部是否遮挡

本文件实现可训练的 S11（注意力定位）与 S12（遮挡分类），并封装为统一网络
EyeOcclusionNet，供 train_eye.py 多任务训练。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLocalizationNet(nn.Module):
    """S11 注意力引导的眼部定位网络（双分支）。

    输入：人脸图 x, shape (B, 3, H, W)
    输出：
        feat : (B, 64, H/8, W/8) 第二卷积神经网络（深层）的特征图
        attn : (B, 1, H, W)      注意力图（粗糙眼部位置，值域 [0,1]）
        kp   : (B, 4)            双眼中心坐标 (左x, 左y, 右x, 右y)，归一化到 [0,1]

    - deep_branch（第二卷积神经网络，深层）：编码人脸 -> 1x1 卷积出注意力图
    - shallow_branch（第一卷积神经网络，浅层）：concat(原图, 注意力图) -> 回归精细坐标
    """

    def __init__(self, in_channels=3, num_keypoints=4):
        super().__init__()
        # 第二卷积神经网络（深层）：出粗糙分割结果图 = 注意力图
        self.deep_branch = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.attn_head = nn.Conv2d(64, 1, 1)

        # 第一卷积神经网络（浅层）：只关注注意力图给出的位置，预测精细坐标
        self.shallow_branch = nn.Sequential(
            nn.Conv2d(in_channels + 1, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.kp_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, num_keypoints),
            nn.Sigmoid(),
        )

    def forward(self, x):
        feat = self.deep_branch(x)
        attn = self.attn_head(feat)
        # 上采样回原图尺寸，作为注意力图
        attn = F.interpolate(attn, size=x.shape[-2:], mode="bilinear",
                             align_corners=False)
        attn = torch.sigmoid(attn)

        # 浅层网络只关注注意力图给出的位置
        guided = torch.cat([x, attn], dim=1)
        kp = self.kp_head(self.shallow_branch(guided))
        return feat, attn, kp


def crop_eye_features(feat, kp, window=8, rel_radius=0.25):
    """根据眼部位置从特征图中获取眼部特征（S12 第 1 步，可微分）。

    以双眼中心为裁剪窗口中心，在深层特征图上做 grid_sample 局部采样，
    双眼特征取平均作为"眼部特征"。

    feat : (B, C, Hf, Wf) 深层特征图
    kp   : (B, 4) 归一化双眼中心 (lx, ly, rx, ry)，值域 [0,1]
    返回 : (B, C, window, window)
    """
    B = feat.size(0)
    device = feat.device
    t = torch.linspace(-1, 1, window, device=device)
    gy, gx = torch.meshgrid(t, t, indexing="ij")
    base = torch.stack([gx, gy], dim=-1).view(1, window, window, 2)

    crops = []
    for i in range(2):  # 左眼 / 右眼
        cx = (kp[:, 2 * i] * 2 - 1).view(B, 1, 1, 1)
        cy = (kp[:, 2 * i + 1] * 2 - 1).view(B, 1, 1, 1)
        center = torch.cat([cx, cy], dim=-1)          # (B,1,1,2)
        grid = center + base * rel_radius             # 裁剪窗口相对半径
        crops.append(F.grid_sample(feat, grid, align_corners=True,
                                   padding_mode="border"))
    return sum(crops) / len(crops)


class OcclusionClassifier(nn.Module):
    """S12 遮挡分类器（权利要求 1 字面流程）。

    眼部特征 (B, C, w, w)
      -> 反卷积链逐级 2x 上采样，直到不小于原图尺寸，再中心裁剪到与原图相同
      -> 滑动步长为预设值(stride=2)的反卷积，得到大于原图的图像
      -> 卷积提取特征 -> 全局池化得到特征向量
      -> 分类器输出"遮挡/未遮挡"
    """

    def __init__(self, in_channels=64, num_classes=2, max_up_layers=5):
        super().__init__()
        # 反卷积上采样链（每层 2x）：8->16->32->64->128->256
        chs = [in_channels, 32, 32, 16, 16, 16][:max_up_layers + 1]
        self.deconvs = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1),
                nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            ) for c_in, c_out in zip(chs[:-1], chs[1:])
        ])
        last_c = chs[-1]
        # 滑动步长为预设值的卷积处理：stride=2 反卷积，图像尺寸大于原图
        self.slide = nn.ConvTranspose2d(last_c, last_c, 4, stride=2, padding=1)
        # 特征提取 -> 特征向量
        self.feat_conv = nn.Sequential(
            nn.Conv2d(last_c, last_c, 3, padding=1),
            nn.BatchNorm2d(last_c), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(last_c, num_classes)

    def forward(self, eye_feat, out_size):
        """eye_feat: (B,C,w,w)；out_size: 原图 (H, W)。"""
        H, W = out_size
        f = eye_feat
        # 反卷积处理而得到与原图像大小相同的图像
        for block in self.deconvs:
            f = block(f)
            if f.shape[-2] >= H and f.shape[-1] >= W:
                break
        f = f[:, :, :H, :W]                    # 裁剪到与原图相同尺寸
        f = self.slide(f)                      # 尺寸大于原图
        f = self.feat_conv(f)
        v = self.pool(f).flatten(1)            # 特征向量
        return self.fc(v)                      # 分类器输出遮挡概率


class EyeOcclusionNet(nn.Module):
    """眼部遮挡检测整体网络：S11 注意力定位 + S12 遮挡分类。

    forward 返回三元组 (attn, kp, logits)：
        attn   : (B, 1, H, W) 注意力图
        kp     : (B, 4) 双眼中心坐标（归一化）
        logits : (B, num_classes) 遮挡分类 logits
    """

    def __init__(self, num_classes=2, num_keypoints=4):
        super().__init__()
        self.localization = AttentionLocalizationNet(num_keypoints=num_keypoints)
        self.classifier = OcclusionClassifier(in_channels=64,
                                              num_classes=num_classes)

    def forward(self, x):
        feat, attn, kp = self.localization(x)
        # 根据眼部位置从特征图中获取眼部特征 -> 反卷积 -> 分类
        eye_feat = crop_eye_features(feat, kp)
        logits = self.classifier(eye_feat, x.shape[-2:])
        return attn, kp, logits


if __name__ == "__main__":
    net = EyeOcclusionNet(num_classes=2)
    x = torch.randn(2, 3, 128, 128)
    attn, kp, logits = net(x)
    print("注意力图:", tuple(attn.shape))   # (2, 1, 128, 128)
    print("眼部坐标:", tuple(kp.shape))      # (2, 4)
    print("遮挡 logits:", tuple(logits.shape))  # (2, 2)
    print("参数量:", sum(p.numel() for p in net.parameters()))
