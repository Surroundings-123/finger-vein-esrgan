"""MTCNN：多任务级联卷积网络（静脉识别专利 ZL201910620017.X 的特征提取模块）

三级级联：P-Net -> R-Net -> O-Net
每个网络输出三个分支：分类(cls) + 边界框回归(box) + 特征点定位(landmark)

静脉识别专利中特征点数量为 55（55 个点 x 2 坐标 = 110 输出）。

结构忠实专利权利要求 1 的描述：
  - P-Net：全卷积，输入 12x12，输出分类/边界框/特征点三分支
  - R-Net：卷积后经 FC(4096) -> FC(4096) -> FC(128)，再分三分支
  - O-Net：卷积后经 FC(4096) -> FC(4096) -> FC(257)，再分三分支

  说明：专利原文写 R-Net 为「4096 -> 4096 -> 128」、O-Net 为「4096 -> 4096 -> 257」，
  此处严格照实实现。但需注意两层 4096 全连接会带来约 3~4 千万参数量，在小规模静脉
  数据集上极易过拟合。实际训练可用 fc_hidden 下调（如 128/256，即原版 MTCNN 的规模）
  以稳定收敛；默认保持专利值以保证「忠实复现」。
"""
import torch
import torch.nn as nn


class PNet(nn.Module):
    """候选网络：12x12x3 输入，快速粗筛，全卷积输出"""

    def __init__(self, num_landmarks=55):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 10, 3, 1),    # 12x12 -> 10x10
            nn.PReLU(),
            nn.MaxPool2d(2, 2),         # 10x10 -> 5x5
            nn.Conv2d(10, 16, 3, 1),   # 5x5 -> 3x3
            nn.PReLU(),
            nn.Conv2d(16, 32, 3, 1),   # 3x3 -> 1x1
            nn.PReLU(),
        )
        self.conv_cls = nn.Conv2d(32, 1, 1, 1)
        self.conv_box = nn.Conv2d(32, 4, 1, 1)
        self.conv_land = nn.Conv2d(32, num_landmarks * 2, 1, 1)

    def forward(self, x):
        f = self.features(x)
        cls = torch.sigmoid(self.conv_cls(f))
        box = self.conv_box(f)
        land = self.conv_land(f)
        return cls, box, land


class RNet(nn.Module):
    """精炼网络：24x24x3 输入

    专利结构：卷积 -> FC(4096) -> FC(4096) -> FC(128) -> 三分支(cls/box/landmark)
    """

    def __init__(self, num_landmarks=55, fc_hidden=4096):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 28, 3, 1),    # 24 -> 22
            nn.PReLU(),
            nn.MaxPool2d(3, 2),         # 22 -> 10
            nn.Conv2d(28, 48, 3, 1),   # 10 -> 8
            nn.PReLU(),
            nn.MaxPool2d(3, 2),         # 8 -> 3
            nn.Conv2d(48, 64, 2, 1),   # 3 -> 2
            nn.PReLU(),
        )
        fc_in = self._compute_fc_in(24)
        # 专利权利要求1：FC(4096) -> FC(4096) -> FC(128)
        self.fc1 = nn.Linear(fc_in, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, fc_hidden)
        self.fc3 = nn.Linear(fc_hidden, 128)
        self.prelu = nn.PReLU()
        self.fc_cls = nn.Linear(128, 1)
        self.fc_box = nn.Linear(128, 4)
        self.fc_land = nn.Linear(128, num_landmarks * 2)

    def _compute_fc_in(self, size):
        with torch.no_grad():
            f = self.features(torch.zeros(1, 3, size, size))
            return f.view(1, -1).size(1)

    def forward(self, x):
        f = self.features(x)
        f = f.view(f.size(0), -1)
        f = self.prelu(self.fc1(f))
        f = self.prelu(self.fc2(f))
        f = self.prelu(self.fc3(f))
        cls = torch.sigmoid(self.fc_cls(f))
        box = self.fc_box(f)
        land = self.fc_land(f)
        return cls, box, land


class ONet(nn.Module):
    """输出网络：48x48x3 输入，最精细

    专利结构：卷积 -> FC(4096) -> FC(4096) -> FC(257) -> 三分支(cls/box/landmark)
    """

    def __init__(self, num_landmarks=55, fc_hidden=4096):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1),    # 48 -> 46
            nn.PReLU(),
            nn.MaxPool2d(3, 2),         # 46 -> 22
            nn.Conv2d(32, 64, 3, 1),   # 22 -> 20
            nn.PReLU(),
            nn.MaxPool2d(3, 2),         # 20 -> 9
            nn.Conv2d(64, 64, 3, 1),   # 9 -> 7
            nn.PReLU(),
            nn.MaxPool2d(2, 2),         # 7 -> 3
            nn.Conv2d(64, 128, 2, 1),  # 3 -> 2
            nn.PReLU(),
        )
        fc_in = self._compute_fc_in(48)
        # 专利权利要求1：FC(4096) -> FC(4096) -> FC(257)
        self.fc1 = nn.Linear(fc_in, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, fc_hidden)
        self.fc3 = nn.Linear(fc_hidden, 257)
        self.prelu = nn.PReLU()
        self.fc_cls = nn.Linear(257, 1)
        self.fc_box = nn.Linear(257, 4)
        self.fc_land = nn.Linear(257, num_landmarks * 2)

    def _compute_fc_in(self, size):
        with torch.no_grad():
            f = self.features(torch.zeros(1, 3, size, size))
            return f.view(1, -1).size(1)

    def forward(self, x):
        f = self.features(x)
        f = f.view(f.size(0), -1)
        f = self.prelu(self.fc1(f))
        f = self.prelu(self.fc2(f))
        f = self.prelu(self.fc3(f))
        cls = torch.sigmoid(self.fc_cls(f))
        box = self.fc_box(f)
        land = self.fc_land(f)
        return cls, box, land


class MTCNN(nn.Module):
    """三级网络整体封装，便于统一调用"""

    def __init__(self, num_landmarks=55, fc_hidden=4096):
        super().__init__()
        self.pnet = PNet(num_landmarks)
        self.rnet = RNet(num_landmarks, fc_hidden)
        self.onet = ONet(num_landmarks, fc_hidden)

    def forward(self, x):
        return self.pnet(x), self.rnet(x), self.onet(x)


if __name__ == "__main__":
    # 默认 fc_hidden=4096 会打印较大参数量；冒烟可用 fc_hidden=128 快速验证
    for net, size in [(PNet(), 12), (RNet(fc_hidden=128), 24), (ONet(fc_hidden=128), 48)]:
        x = torch.randn(2, 3, size, size)
        cls, box, land = net(x)
        print(f"{net.__class__.__name__}: "
              f"cls{tuple(cls.shape)} box{tuple(box.shape)} land{tuple(land.shape)}")

    m = MTCNN(num_landmarks=55, fc_hidden=128)
    print("MTCNN(fc_hidden=128) 总参数量(M):",
          sum(p.numel() for p in m.parameters()) / 1e6)
