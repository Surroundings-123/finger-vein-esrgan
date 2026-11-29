"""鼻咽癌多模态 MRI 分割网络（专利 ZL202210817199.1 / CN115187613B 复现）

专利七步流程（本文件实现 S2~S7 的可训练核心）：
  S1  输入 3 模态 MRI（T1 / T1C / T2）
  S2  共享编码器（3D U-Net 编码器）提取各模态视觉特征 X1/X2/X3
  S3  通道注意力（ECANet 风格）：GAP -> 权重共享 1D 卷积(自适应核 k) -> 融合 -> Sigmoid
      WC = σ( Conv_k(Pavg(X1)) + Conv_k(Pavg(X2)) + Conv_k(Pavg(X3)) )
  S4  空间注意力：沿通道轴 GAP -> Concat -> 3×3×3 卷积 -> Sigmoid
      WS = σ( Conv3x3x3([Pavg(X1); Pavg(X2); Pavg(X3)]) )
  S5  融合重标定：残差相加 F = Σ_i (Xi ⊙ WC ⊙ WS)
  S6  图卷积全局推理（GloRe 风格）：坐标空间特征 -> 投影到交互空间 -> 图卷积传播
      -> 逆投影 -> 残差相加
  S7  解码器（3D U-Net 解码器）-> 分割结果

用法：见 train_npc.py；模型前向见 __main__ 冒烟测试。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _eca_kernel(channels, gamma=2, b=1):
    """ECANet 自适应 1D 卷积核：k = |log2(C)/gamma + b/gamma|_odd。"""
    k = int(abs(math.log2(channels) / gamma + b / gamma))
    return k if k % 2 == 1 else k + 1


def double_conv3d(in_c, out_c):
    """3D 双卷积块（conv+BN+ReLU ×2，尺寸不变）。"""
    return nn.Sequential(
        nn.Conv3d(in_c, out_c, 3, padding=1), nn.BatchNorm3d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv3d(out_c, out_c, 3, padding=1), nn.BatchNorm3d(out_c),
        nn.ReLU(inplace=True),
    )


class SharedEncoder3D(nn.Module):
    """S2 共享编码器：同一套权重对每个模态分别编码。

    输出 skip（全分辨率，base 通道）与 bottleneck（1/4 分辨率，base*4 通道）。
    """

    def __init__(self, base=16):
        super().__init__()
        self.enc1 = double_conv3d(1, base)
        self.enc2 = double_conv3d(base, base * 2)
        self.enc3 = double_conv3d(base * 2, base * 4)
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        """x: (B, 1, D, H, W) -> (skip, bottleneck)"""
        s0 = self.enc1(x)                       # base, 全分辨率
        s1 = self.enc2(self.pool(s0))           # base*2, 1/2
        s2 = self.enc3(self.pool(s1))           # base*4, 1/4
        return s0, s2


class MultiModalFusion(nn.Module):
    """S3~S5 通道注意力 + 空间注意力 + 融合重标定。

    输入 xs: 各模态的 bottleneck 特征 [X1, X2, ...]，各 (B, C, D, H, W)
    输出: 融合重标定后的特征 (B, C, D, H, W)

    S3: WC = σ( Conv_k(Σ_i Pavg(Xi)) )，权重共享的 1D 卷积（ECANet 风格，核 k 自适应）
    S4: WS = σ( Conv3x3x3([Pavg_c(X1); Pavg_c(X2); ...]) )，沿通道轴 GAP 后 Concat
    S5: F = Σ_i (Xi ⊙ WC ⊙ WS)，逐元素相乘后相加（融合重标定）
    """

    def __init__(self, channels, num_modalities=3):
        super().__init__()
        k = _eca_kernel(channels)
        # 权重共享的 1D 卷积（ECANet 风格通道注意力）
        self.channel_conv = nn.Conv1d(channels, channels, k, padding=k // 2, bias=False)
        # 空间注意力：concat 各模态的通道 GAP -> 3x3x3 卷积
        self.spatial_conv = nn.Conv3d(num_modalities, 1, 3, padding=1)

    def forward(self, xs):
        # ---- S3 通道注意力：WC = σ( Conv_k(Σ Pavg(Xi)) ) ----
        s = sum(F.adaptive_avg_pool3d(x, 1) for x in xs)   # (B,C,1,1,1)
        wc = s.squeeze(-1).squeeze(-1).squeeze(-1)          # (B,C)
        wc = self.channel_conv(wc.unsqueeze(-1)).squeeze(-1)  # (B,C)
        wc = torch.sigmoid(wc).view(s.size(0), s.size(1), 1, 1, 1)

        # ---- S4 空间注意力：WS = σ( Conv3x3x3([Pavg_c(Xi)]) ) ----
        gc = [x.mean(dim=1, keepdim=True) for x in xs]      # 各 (B,1,D,H,W)
        ws = torch.sigmoid(self.spatial_conv(torch.cat(gc, dim=1)))  # (B,1,D,H,W)

        # ---- S5 融合重标定：F = Σ_i Xi ⊙ WC ⊙ WS ----
        out = sum(x * wc * ws for x in xs)
        return out


class GloReUnit3D(nn.Module):
    """S6 图卷积全局推理（GloRe 风格，对应权利要求 1 步骤 S6.1~S6.5 与权利要求 8）。

    S6.1 坐标空间特征图（reduce 1x1x1 卷积）
    S6.2 构建特征交互图：节点集合(交互空间节点) + 可学习邻接矩阵 A
    S6.3 投影到特征交互空间（1x1x1 投影 + softmax 归一化，度量特征实例关系），
         图卷积对特征节点传播与交互推理；邻接矩阵按权利要求 8 做拉普拉斯平滑
         A_hat = A + I 并行归一化
    S6.4 逆投影回坐标空间
    S6.5 与坐标空间特征图残差相加，得到最终特征图
    """

    def __init__(self, channels, n_nodes=64):
        super().__init__()
        self.n_nodes = n_nodes
        self.reduce = nn.Conv3d(channels, channels, 1)
        # 坐标空间 -> 特征交互空间 投影
        self.proj = nn.Conv3d(channels, n_nodes, 1)
        # 特征交互图邻接矩阵（权利要求 8：拉普拉斯平滑更新后用于图卷积）
        self.adj = nn.Parameter(torch.zeros(n_nodes, n_nodes))
        nn.init.xavier_uniform_(self.adj)
        # 节点空间图卷积（1x1 节点卷积）
        self.node_conv = nn.Conv1d(n_nodes, n_nodes, 1)
        # 特征交互空间 -> 坐标空间 逆投影
        self.reproj = nn.Conv3d(n_nodes, channels, 1)

    def forward(self, x):
        B, C, D, H, W = x.shape
        N = self.n_nodes
        feat = self.reduce(x)                       # S6.1 坐标空间特征图
        nodes = self.proj(feat).view(B, N, -1)      # S6.3 投影到交互空间
        nodes = F.softmax(nodes, dim=-1)            # 投影归一化（度量特征实例关系）
        # 拉普拉斯平滑邻接矩阵：A_hat = A + I，行归一化
        A_hat = self.adj + torch.eye(N, device=self.adj.device)
        A_hat = A_hat / A_hat.sum(dim=1, keepdim=True).clamp(min=1e-6)
        g = torch.einsum("mn,bnl->bml", A_hat, nodes)  # 图卷积传播与交互推理
        g = self.node_conv(g)                       # 节点卷积
        g = g.view(B, N, D, H, W)
        out = self.reproj(g)                        # S6.4 逆投影回坐标空间
        return x + out                              # S6.5 残差相加


class NPCNet(nn.Module):
    """鼻咽癌多模态 MRI 分割网络（3D U-Net + 注意力融合 + GloRe）。

    输入: x (B, M, D, H, W)，M = 模态数（默认 3：T1/T1C/T2，单通道各一；
        权利要求 4 的单模态共享编码器预训练时 M=1）
    输出: logits (B, num_classes, D, H, W)
    """

    def __init__(self, base=16, num_classes=2, n_nodes=64, num_modalities=3):
        super().__init__()
        self.base = base
        self.encoder = SharedEncoder3D(base)
        self.fusion = MultiModalFusion(base * 4, num_modalities)
        self.glore = GloReUnit3D(base * 4, n_nodes)

        # 解码器（3D U-Net）
        self.up1 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
        self.dec1 = double_conv3d(base * 2, base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
        self.dec2 = double_conv3d(base * 2, base)
        self.final = nn.Conv3d(base, num_classes, 1)

    def forward(self, x):
        B, M, D, H, W = x.shape
        # 共享编码器逐模态编码（S2）
        skips, bottlenecks = [], []
        for i in range(M):
            s0, s2 = self.encoder(x[:, i:i + 1])   # 单通道输入
            skips.append(s0)                        # base, 全分辨率
            bottlenecks.append(s2)                  # base*4, 1/4
        skip = sum(skips)                           # 残差融合 skip（base）

        f = self.fusion(bottlenecks)                # S3~S5 注意力融合
        f = self.glore(f)                           # S6 图卷积全局推理

        # 解码器（S7）
        d = self.up1(f)                             # base*2, 1/2
        d = self.dec1(d)                            # base*2, 1/2
        d = self.up2(d)                             # base, 全分辨率
        d = torch.cat([d, skip], dim=1)             # 跳跃连接
        d = self.dec2(d)
        return self.final(d)


if __name__ == "__main__":
    net = NPCNet(base=16, num_classes=2)
    x = torch.randn(1, 3, 32, 32, 32)
    y = net(x)
    print("分割 logits:", tuple(y.shape))  # (1, 2, 32, 32, 32)
    print("参数量:", sum(p.numel() for p in net.parameters()))
