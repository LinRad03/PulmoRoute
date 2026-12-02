"""Random-initialization encoders, common JEPA objective and M2 fusion."""

import copy
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def init_common(module, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for (name, m) in module.named_modules():
            if name.endswith('dt_proj'):
                continue
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                m.p = 0.0
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None and (not getattr(m.bias, '_no_reinit', False)):
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, nn.BatchNorm3d, nn.InstanceNorm3d)):
                m.eps = 1e-05
                if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.momentum = 0.1
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                if hasattr(m, 'reset_running_stats'):
                    m.reset_running_stats()


class YOLOVolume(nn.Module):

    def __init__(self):
        super().__init__()
        import ultralytics
        from ultralytics.nn.tasks import DetectionModel

        configuration = Path(ultralytics.__file__).parent / "cfg/models/11/yolo11.yaml"
        base = DetectionModel(str(configuration), ch=4, nc=1, verbose=False)
        self.layers = nn.ModuleList(list(base.model.children())[:-1])
        self.save = set(base.save)
        self.outputs = (16, 19, 22)

    def forward(self, volume):
        (b, c, h, w, z) = volume.shape
        x = volume.permute(0, 4, 1, 2, 3).reshape(b * z, c, h, w)
        saved = []
        out = []
        for m in self.layers:
            if m.f != -1:
                x = saved[m.f] if isinstance(m.f, int) else [x if j == -1 else saved[j] for j in m.f]
            x = m(x)
            saved.append(x if m.i in self.save else None)
            if m.i in self.outputs:
                out.append(x.reshape(b, z, *x.shape[1:]).permute(0, 2, 3, 4, 1).contiguous())
        assert len(out) == 3
        return out


class Encoder(nn.Module):

    def __init__(self, kind, seed):
        super().__init__()
        self.kind = kind
        torch.manual_seed(seed)
        if kind in ['E0', 'E1', 'E2']:
            from .mamba_backbones import MambaContextUNet, PyramidEncoder

            shared = MambaContextUNet()
            init_common(shared, seed)
            shared_state = shared.state_dict()
            if kind == 'E0':
                self.backbone = shared
                channels = 16
            else:
                self.backbone = PyramidEncoder(fuse=kind == 'E2')
                self.backbone.backbone.load_state_dict(shared_state)
                init_common(self.backbone.lateral, seed + 10000)
                channels = 768
        elif kind == 'E3':
            self.backbone = YOLOVolume()
            init_common(self.backbone, seed)
            channels = 448
        else:
            raise ValueError(kind)
        self.project = nn.Conv3d(channels, 256, 1)
        init_common(self.project, seed + 20000)
        self.native_channel_count = channels
        self.last_native_shapes = []

    def forward(self, x):
        maps = self.backbone(x)
        maps = [maps] if torch.is_tensor(maps) else maps
        self.last_native_shapes = [list(t.shape[1:]) for t in maps]
        z = torch.cat([F.adaptive_avg_pool3d(t, (4, 4, 4)) for t in maps], 1)
        return self.project(z)


class CommonJEPA(nn.Module):

    def __init__(self, kind, seed):
        super().__init__()
        self.student = Encoder(kind, seed)
        self.teacher = copy.deepcopy(self.student).requires_grad_(False).eval()
        self.predictor = nn.Sequential(nn.Conv3d(256, 128, 1), nn.GELU(), nn.Conv3d(128, 256, 1))
        init_common(self.predictor, seed + 30000)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.train(mode)
        for m in self.teacher.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                m.eval()
        return self

    def forward(self, x, mask):
        masked = x.clone()
        masked[:, :1].masked_fill_(mask, 0)
        s = self.student(masked)
        prediction = self.predictor(s)
        with torch.no_grad():
            target = self.teacher(x)
            target = F.layer_norm(target.movedim(1, -1).float(), (256,)).movedim(-1, 1)
        selected = F.adaptive_max_pool3d(mask.float(), (4, 4, 4))[:, 0]
        per = F.smooth_l1_loss(prediction.float(), target, reduction='none').mean(1)
        loss = (per * selected).sum() / selected.sum().clamp_min(1)
        return (loss, dict(target_variance=target.var((0, 2, 3, 4)).mean().detach(), student_variance=s.float().var((0, 2, 3, 4)).mean().detach(), masked_tokens=selected.sum().detach()))

    @torch.no_grad()
    def ema(self, decay=0.996):
        for (t, s) in zip(self.teacher.parameters(), self.student.parameters()):
            t.lerp_(s, 1 - decay)
        for (t, s) in zip(self.teacher.buffers(), self.student.buffers()):
            if t.is_floating_point():
                t.lerp_(s, 1 - decay)
            else:
                t.copy_(s)


def make_mask(batch, seed, step, slot, device='cuda'):
    g = torch.Generator().manual_seed(seed * 1000003 + step * 1009 + slot)
    order = torch.rand(batch, 64, generator=g).argsort(1)[:, :25]
    m = torch.zeros(batch, 64)
    m.scatter_(1, order, 1)
    fingerprint = hashlib.sha256(m.numpy().tobytes()).hexdigest()
    return (F.interpolate(m.reshape(batch, 1, 4, 4, 4), size=(64, 64, 64), mode='nearest').to(device).bool(), fingerprint)


class NeuroCTA(nn.Module):

    def __init__(self, tasks=18):
        super().__init__()
        self.norm_attn = nn.LayerNorm(256, eps=1e-06)
        self.norm_mlp = nn.LayerNorm(256, eps=1e-06)
        self.attention_V = nn.Linear(256, 128)
        self.gating_V = nn.Linear(256, 128)
        self.W = nn.Linear(128, tasks)
        self.mlp = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, tasks))
        self.dropout = nn.Dropout(0.1)
        self.output_bias = nn.Parameter(torch.zeros(tasks))
        self.output_scale = nn.Parameter(torch.ones(tasks))
        self.apply(self.init)

    @staticmethod
    def init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x, mask, y=None, weights=None, explain=False):
        if not mask.any(1).all():
            raise ValueError('empty_bag')
        h = self.dropout(self.norm_attn(x))
        scores = self.W(self.attention_V(h).tanh() * self.gating_V(h).sigmoid())
        attention = scores.masked_fill(~mask[:, :, None], -torch.inf).softmax(1)
        local = self.mlp(self.dropout(self.norm_mlp(x)))
        logits = (attention * local).sum(1) * self.output_scale + self.output_bias
        out = {'probability': logits.sigmoid(), 'logits': logits, 'attention': attention}
        if explain:
            out["local_scores"] = local
        if y is not None:
            out['per_case_loss'] = (F.binary_cross_entropy_with_logits(logits, y.float(), reduction='none') * (torch.where(y.bool(), weights[:, 1], weights[:, 0]) if weights is not None else 1)).mean(1)
        return out


class Fusion(nn.Module):
    """Registered M2_FULL query-level fusion for aligned four-expert features."""

    def __init__(self, kind, seed):
        if kind != "M2_FULL":
            raise ValueError(f"Unsupported fusion model {kind!r}")
        super().__init__()
        torch.manual_seed(seed)
        self.kind = kind
        self.head = NeuroCTA()
        self.projections = nn.ModuleList(nn.Linear(256, 256) for _ in range(4))
        for projection in self.projections:
            nn.init.eye_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.gate = nn.Sequential(nn.Linear(264, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.expert_bias = nn.Parameter(torch.zeros(4))

    def forward(self, x, mask, geometry, explain=False):
        union = mask.any(1)
        if not union.any(1).all():
            raise ValueError("A case has no valid queries")
        z = torch.stack([projection(x[:, i]) for i, projection in enumerate(self.projections)], 1)
        mean = (z * mask[:, :, :, None]).sum(1) / mask.sum(1).clamp_min(1)[:, :, None]
        diff = ((z - mean[:, None]) ** 2).mean(-1, keepdim=True)
        coords = geometry[:, None].expand(-1, 4, -1, -1)
        inputs = torch.cat([F.layer_norm(z, (256,)), diff, coords, mask[:, :, :, None].float()], -1)
        scores = self.gate(inputs).squeeze(-1) + self.expert_bias[None, :, None]
        weight = scores.masked_fill(~mask, -1e9).softmax(1) * mask
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-12)
        fused = F.layer_norm((z * weight[:, :, :, None]).sum(1), (256,))
        out = self.head(fused, union, explain=explain)
        out.update(gate=weight, union=union)
        return out
