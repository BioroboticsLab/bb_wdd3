"""
3D versions of the YOLOv9 / GELAN neck parts (Wang et al. 2024, "YOLOv9: Learning What You Want to Learn
Using Programmable Gradient Information"), written for video features (B, C, T, H, W).

Wiring follows YOLOv9 (SPPELAN, RepNCSPELAN4 with one repeat, AConv). Differences from the 2D originals:
  * every 3x3 convolution is factorised into spatial 1x3x3 + temporal 3x1x1, like the R(2+1)D backbone,
    with the middle width equal to the output width (fewer weights than a full 3x3x3)
  * GroupNorm + SiLU, like the heads (the originals use BatchNorm + SiLU)
  * plain convolutions instead of the re-parameterised RepConv
  * pooling, down- and up-sampling act on time as well as height and width
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv1(c_in: int, c_out: int) -> nn.Sequential:
    """1x1x1 convolution -> GroupNorm -> SiLU."""
    return nn.Sequential(nn.Conv3d(c_in, c_out, 1, bias=False), nn.GroupNorm(16, c_out), nn.SiLU(inplace=True))


def conv2plus1(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    """A 3x3x3 convolution factorised into spatial 1x3x3 and temporal 3x1x1, each with GroupNorm + SiLU."""
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, (1, 3, 3), stride=(1, stride, stride), padding=(0, 1, 1), bias=False),
        nn.GroupNorm(16, c_out),
        nn.SiLU(inplace=True),
        nn.Conv3d(c_out, c_out, (3, 1, 1), stride=(stride, 1, 1), padding=(1, 0, 0), bias=False),
        nn.GroupNorm(16, c_out),
        nn.SiLU(inplace=True),
    )


class Bottleneck3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.cv1 = conv2plus1(channels, channels)
        self.cv2 = conv2plus1(channels, channels)

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


class CSP3D(nn.Module):
    """RepNCSP: two 1x1x1 branches, one of them through n bottlenecks, concatenated and merged."""

    def __init__(self, c_in: int, c_out: int, n: int = 1):
        super().__init__()
        hidden = c_out // 2
        self.cv1 = conv1(c_in, hidden)
        self.cv2 = conv1(c_in, hidden)
        self.blocks = nn.Sequential(*(Bottleneck3D(hidden) for _ in range(n)))
        self.cv3 = conv1(2 * hidden, c_out)

    def forward(self, x):
        return self.cv3(torch.cat((self.blocks(self.cv1(x)), self.cv2(x)), 1))


class ELAN3D(nn.Module):
    """RepNCSPELAN4: split the channels, two chained CSP + convolution stages, concatenate everything."""

    def __init__(self, c_in: int, c_out: int, c_hidden: int, c_branch: int):
        super().__init__()
        self.cv1 = conv1(c_in, c_hidden)
        self.cv2 = nn.Sequential(CSP3D(c_hidden // 2, c_branch), conv2plus1(c_branch, c_branch))
        self.cv3 = nn.Sequential(CSP3D(c_branch, c_branch), conv2plus1(c_branch, c_branch))
        self.cv4 = conv1(c_hidden + 2 * c_branch, c_out)

    def forward(self, x):
        parts = list(self.cv1(x).chunk(2, 1))
        parts.append(self.cv2(parts[-1]))
        parts.append(self.cv3(parts[-1]))
        return self.cv4(torch.cat(parts, 1))


class SPPELAN3D(nn.Module):
    """
    Spatio-temporal pyramid pooling: 1x1x1, three max pools in a row, concatenate, 1x1x1.
    The unpooled features are kept next to the pooled ones. On layer4 (2 time steps) the temporal part
    of the pooling amounts to one whole-clip summary.
    """

    def __init__(self, c_in: int = 512, c_out: int = 512, c_hidden: int = 256, kernel=(3, 5, 5)):
        super().__init__()
        self.cv1 = conv1(c_in, c_hidden)
        self.pool = nn.MaxPool3d(kernel, stride=1, padding=tuple(k // 2 for k in kernel))
        self.cv2 = conv1(4 * c_hidden, c_out)

    def forward(self, x):
        parts = [self.cv1(x)]
        for _ in range(3):
            parts.append(self.pool(parts[-1]))
        return self.cv2(torch.cat(parts, 1))


class AConv3D(nn.Module):
    """AConv: light average pooling, then a strided convolution. Halves time, height and width."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = conv2plus1(c_in, c_out, stride=2)

    def forward(self, x):
        return self.conv(F.avg_pool3d(x, kernel_size=2, stride=1))


class GELANPAN3D(nn.Module):
    """
    GELAN path aggregation over layer2, layer3 and layer4, with one output at the layer3 size so the
    heads stay unchanged. Channel widths follow YOLOv9-c.

        layer4 (512, 2, 14, 14) --up--+ layer3 --> ELAN = t3 (256, 4, 28, 28)
        t3 --up--+ layer2 (128, 8, 56, 56) --> ELAN = t2 (128, 8, 56, 56)
        AConv(t2) + t3 --> ELAN = output (256, 4, 28, 28)
    """

    def __init__(self):
        super().__init__()
        self.top_down3 = ELAN3D(512 + 256, 256, 256, 128)
        self.top_down2 = ELAN3D(256 + 128, 128, 128, 64)
        self.down = AConv3D(128, 128)
        self.bottom_up3 = ELAN3D(128 + 256, 256, 256, 128)

    @staticmethod
    def _up(x, like):
        return F.interpolate(x, size=like.shape[2:], mode='nearest')

    def forward(self, p2, p3, p4):
        t3 = self.top_down3(torch.cat((self._up(p4, p3), p3), 1))
        t2 = self.top_down2(torch.cat((self._up(t3, p2), p2), 1))
        return self.bottom_up3(torch.cat((self.down(t2), t3), 1))
