"""阴道管协同分割网络（专利 ZL202411915390.5 / CN119741495B 复现）

专利完整流程 = 可训练核心 + 非可训练后处理：

- 可训练核心（本文件）：
    多通道/多帧特征提取 -> LSTM 时序建模（轮廓/形状动态变化）-> U-Net 病灶分割
  对应权利要求 2 的"多通道特征提取 + 时序特征提取（第一时序模型）"与
  权利要求 3 的"U-net 网络病灶区域分割"。

- 非可训练后处理（见根目录 vagina_seg_pipeline.py）：
    图割 / 多方向协同拓扑约束（权利要求 4）、贝塞尔先验曲线 / 曲率分布 /
    自适应网格细化（权利要求 5）、曲率能量泛函再分割（权利要求 6）、
    增强渲染（权利要求 8）。

组件说明：
- MultiChannelEncoder：2D U-Net 编码器，共享权重逐帧提取特征（对应"多通道特征提取"）
- TemporalLSTM：对逐帧 bottleneck 全局池化得到的形状描述子做 LSTM，提取时序动态
  （对应专利"第一时序模型提取动态变化特征 + 第二时序模型检测相邻轮廓差异"的简化）
- UNetDecoder：融合时序特征，对参考帧做病灶分割
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def double_conv2d(in_c, out_c):
    """2D 双卷积块（conv+BN+ReLU ×2，尺寸不变）。"""
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class MultiChannelEncoder(nn.Module):
    """多通道/多帧特征提取：共享权重的 2D U-Net 编码器。

    输入单帧 (B, 1, H, W)，输出多尺度特征 s0/s1/s2。
    """

    def __init__(self, in_c=1, base=16):
        super().__init__()
        self.enc1 = double_conv2d(in_c, base)
        self.enc2 = double_conv2d(base, base * 2)
        self.enc3 = double_conv2d(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        s0 = self.enc1(x)                 # base,   H,  W
        s1 = self.enc2(self.pool(s0))     # base*2, H/2
        s2 = self.enc3(self.pool(s1))     # base*4, H/4
        return s0, s1, s2


class TemporalLSTM(nn.Module):
    """LSTM 时序建模：对逐帧形状描述子建模动态变化。"""

    def __init__(self, feat_dim, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, feat_dim)

    def forward(self, seq):
        """seq: (B, T, feat_dim) -> 聚合后的时序特征 (B, feat_dim)"""
        out, _ = self.lstm(seq)          # (B, T, hidden)
        return self.fc(out.mean(dim=1))  # (B, feat_dim)


class UNetDecoder(nn.Module):
    """2D U-Net 解码器：上采样 + 跳跃连接 -> 分割。"""

    def __init__(self, base=16, num_classes=1):
        super().__init__()
        self.up1 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec1 = double_conv2d(base * 4, base * 2)
        self.up2 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec2 = double_conv2d(base * 2, base)
        self.final = nn.Conv2d(base, num_classes, 1)

    def forward(self, s2, s1, s0):
        d = self.up1(s2)
        d = torch.cat([d, s1], dim=1)
        d = self.dec1(d)
        d = self.up2(d)
        d = torch.cat([d, s0], dim=1)
        d = self.dec2(d)
        return self.final(d)


class VaginaTubeSegNet(nn.Module):
    """阴道管协同分割网络（可训练核心）。

    输入: x (B, T, 1, H, W)，T 帧管状影像序列
    输出: logits (B, 1, H, W)，参考帧（中间帧）的病灶分割
    """

    def __init__(self, T=4, base=16, num_classes=1, lstm_hidden=64):
        super().__init__()
        self.T = T
        self.encoder = MultiChannelEncoder(1, base)
        self.temporal = TemporalLSTM(base * 4, lstm_hidden)
        self.decoder = UNetDecoder(base, num_classes)

    def forward(self, x):
        B, T, _, H, W = x.shape
        feats = []
        for t in range(T):
            feats.append(self.encoder(x[:, t]))  # 各 (s0, s1, s2)

        # LSTM 时序建模：逐帧 bottleneck 全局池化 -> 形状描述子序列
        bottles = torch.stack([f[2] for f in feats], dim=1)  # (B,T,base*4,H/4,W/4)
        seq = bottles.mean(dim=[3, 4])                        # (B,T,base*4)
        cond = self.temporal(seq)                            # (B,base*4)

        # 参考帧（中间帧）做分割，时序特征作为空间调制
        ref = T // 2
        s0, s1, s2 = feats[ref]
        s2 = s2 + cond.view(B, -1, 1, 1)
        return self.decoder(s2, s1, s0)


if __name__ == "__main__":
    net = VaginaTubeSegNet(T=4, base=16)
    x = torch.randn(2, 4, 1, 64, 64)
    y = net(x)
    print("病灶分割 logits:", tuple(y.shape))  # (2, 1, 64, 64)
    print("参数量:", sum(p.numel() for p in net.parameters()))
