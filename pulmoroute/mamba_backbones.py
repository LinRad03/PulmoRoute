"""Three-dimensional backbones for E0–E2."""

import torch
from monai.networks.nets import BasicUNet
from torch import nn
from torch.nn import functional as F


class SpatialMambaFusion(nn.Module):
    """Four reversible scans over a physical-coordinate-aware [B,C,X,Y,Z] grid."""

    def __init__(self, channels=128):
        super().__init__()
        from mamba_ssm import Mamba
        self.position = nn.Linear(3, channels, bias=False)
        self.norm = nn.LayerNorm(channels)
        self.scan = Mamba(d_model=channels, d_state=16, d_conv=4, expand=2)
        self.scale = nn.Parameter(torch.tensor(0.001))

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != self.position.out_features:
            raise ValueError(f'Expected [B,{self.position.out_features},X,Y,Z], got {tuple(x.shape)}')
        grid = torch.stack(torch.meshgrid(*(torch.linspace(-1, 1, side, device=x.device, dtype=x.dtype) for side in x.shape[2:]), indexing='ij'), dim=-1)
        updates = []
        for axes in ((0, 1, 2), (2, 1, 0)):
            order = (0, 1) + tuple((axis + 2 for axis in axes))
            volume = x.permute(order).contiguous()
            position = grid.permute(*axes + (3,)).reshape(-1, 3)
            tokens = volume.flatten(2).transpose(1, 2)
            tokens = self.norm(tokens + self.position(position))
            for reverse in (False, True):
                sequence = tokens.flip(1) if reverse else tokens
                result = self.scan(sequence)
                if reverse:
                    result = result.flip(1)
                result = result.transpose(1, 2).reshape_as(volume)
                inverse = [order.index(axis) for axis in range(5)]
                updates.append(result.permute(inverse))
        return x + self.scale * torch.stack(updates).mean(0)


class MambaContextUNet(BasicUNet):

    def __init__(self):
        super().__init__(3, 4, 16, features=(8, 16, 32, 64, 128, 16))
        self.spatial_mamba = SpatialMambaFusion(128)

    def forward(self, x):
        x0 = self.conv_0(x)
        x1 = self.down_1(x0)
        x2 = self.down_2(x1)
        x3 = self.down_3(x2)
        x4 = self.spatial_mamba(self.down_4(x3))
        u4 = self.upcat_4(x4, x3)
        u3 = self.upcat_3(u4, x2)
        u2 = self.upcat_2(u3, x1)
        u1 = self.upcat_1(u2, x0)
        return self.final_conv(u1)


class PyramidEncoder(nn.Module):

    def __init__(self, fuse=True):
        super().__init__()
        self.backbone = MambaContextUNet()
        self.fuse = fuse
        for (name, p) in self.backbone.named_parameters():
            if name.startswith(('upcat_', 'final_conv')):
                p.requires_grad_(False)
        self.lateral = nn.ModuleList((nn.Conv3d(c, 256, 1) for c in (32, 64, 128)))

    def forward(self, x):
        b = self.backbone
        x0 = b.conv_0(x)
        x1 = b.down_1(x0)
        x2 = b.down_2(x1)
        x3 = b.down_3(x2)
        x4 = b.spatial_mamba(b.down_4(x3))
        (p3, p4, p5) = [conv(z) for (conv, z) in zip(self.lateral, (x2, x3, x4))]
        if self.fuse:
            p4 = p4 + F.interpolate(p5, size=p4.shape[2:], mode='trilinear', align_corners=False)
            p3 = p3 + F.interpolate(p4, size=p3.shape[2:], mode='trilinear', align_corners=False)
        return [p3, p4, p5]
