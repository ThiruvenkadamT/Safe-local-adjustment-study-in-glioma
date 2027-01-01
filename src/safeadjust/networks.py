"""ResNet-18 on slices and the BrainIAC vision transformer on volumes, each with one output."""

import pickle
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def start_at_rate(head, rate):
    nn.init.zeros_(head.weight)
    nn.init.constant_(head.bias, float(np.log(rate / (1 - rate))))


def resnet18_weights(pretrained=True):
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    return {k: v.clone() for k, v in torchvision.models.resnet18(weights=weights).state_dict().items()}


class SliceNet(nn.Module):
    """ResNet-18 for each slice, mean over slices, one linear output."""

    def __init__(self, cfg, weights, rate):
        super().__init__()
        body = torchvision.models.resnet18(weights=None)
        body.load_state_dict(weights)
        body.fc = nn.Identity()
        self.norm = nn.LayerNorm(512, elementwise_affine=False)
        self.body, self.drop, self.head = body, nn.Dropout(cfg["dropout"]), nn.Linear(512, 1)
        self.local_batch_norm = False
        start_at_rate(self.head, rate)
        parts = [body.conv1, body.bn1, body.layer1, body.layer2, body.layer3, body.layer4]
        for part in parts[: 6 - cfg["trained_blocks"]]:
            part.requires_grad_(False)

    def train(self, mode=True):
        """ImageNet batch statistics are kept, except in the last block under FedBN."""
        super().train(mode)
        for m in self.body.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        if mode and self.local_batch_norm:
            for m in self.body.layer4.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.train()
        return self

    def local_names(self):
        """Prefixes of the layers that stay at each hospital under FedBN."""
        layers = self.body.layer4.named_modules()
        return tuple(f"body.layer4.{n}." for n, m in layers if isinstance(m, nn.BatchNorm2d))

    def forward(self, x):
        n, slices = x.shape[:2]
        features = self.body(x.flatten(0, 1)).view(n, slices, -1).mean(1)
        return self.head(self.drop(self.norm(features))).squeeze(1)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return self.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d))


class MLP(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def forward(self, x):
        return self.linear2(F.gelu(self.linear1(x)))


class Block(nn.Module):
    def __init__(self, width, hidden, heads):
        super().__init__()
        self.mlp, self.norm1 = MLP(width, hidden), nn.LayerNorm(width)
        self.attn, self.norm2 = Attention(width, heads), nn.LayerNorm(width)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbedding(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.patch_embeddings = nn.Conv3d(1, cfg["width"], cfg["patch"], cfg["patch"])
        patches = (cfg["size"] // cfg["patch"]) ** 3
        self.position_embeddings = nn.Parameter(torch.zeros(1, patches, cfg["width"]))

    def forward(self, x):
        return self.patch_embeddings(x).flatten(2).transpose(1, 2) + self.position_embeddings


class BrainViT(nn.Module):
    """3D vision transformer with the layer names of the released BrainIAC weights."""

    def __init__(self, cfg):
        super().__init__()
        self.patch_embedding = PatchEmbedding(cfg)
        self.blocks = nn.ModuleList([Block(cfg["width"], cfg["mlp_width"], cfg["heads"]) for _ in range(cfg["layers"])])
        self.norm = nn.LayerNorm(cfg["width"])

    def forward(self, x, frozen=0):
        with torch.set_grad_enabled(torch.is_grad_enabled() and frozen == 0):
            x = self.patch_embedding(x)
            for block in self.blocks[:frozen]:
                x = block(x)
        for block in self.blocks[frozen:]:
            x = block(x)
        return self.norm(x)[:, 0]


class VolumeNet(nn.Module):
    """BrainIAC for each of the three sequences, joined features, one linear output."""

    def __init__(self, cfg, weights, rate):
        super().__init__()
        self.frozen = cfg["layers"] - cfg["trained_layers"]
        self.body = BrainViT(cfg)
        self.body.load_state_dict(weights)
        self.norm = nn.LayerNorm(cfg["width"], elementwise_affine=False)
        self.drop, self.head = nn.Dropout(cfg["dropout"]), nn.Linear(3 * cfg["width"], 1)
        start_at_rate(self.head, rate)
        self.body.patch_embedding.requires_grad_(False)
        self.body.blocks[: self.frozen].requires_grad_(False)

    def forward(self, x):
        features = self.norm(self.body(x.flatten(0, 1)[:, None], self.frozen))
        return self.head(self.drop(features.view(len(x), -1))).squeeze(1)


class _Ignored:
    """Stands in for anything in a checkpoint that is not a tensor."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return _Ignored()

    def __setitem__(self, key, value):
        pass

    def append(self, value):
        pass

    def extend(self, values):
        pass


class _TensorUnpickler(pickle.Unpickler):
    allowed = {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch.serialization", "_get_layout"),
    }

    def find_class(self, module, name):
        plain = name.endswith("Storage") or name in ("Size", "device", "float32", "float16", "int64")
        if (module, name) in self.allowed or (module == "torch" and plain):
            return super().find_class(module, name)
        return _Ignored


def read_checkpoint(path):
    """Read only the tensors of a checkpoint. Other stored objects are not loaded."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        reader = types.SimpleNamespace(
            Unpickler=_TensorUnpickler, load=lambda f, **k: _TensorUnpickler(f, **k).load(), __name__="tensors_only"
        )
        return torch.load(path, map_location="cpu", weights_only=False, pickle_module=reader)


def brainiac_weights(cfg, path=None):
    net = BrainViT(cfg)
    if cfg["pretrained"]:
        state = read_checkpoint(path)
        state = state.get("state_dict", state)
        state = {k.removeprefix("backbone."): v.float() for k, v in state.items() if k.startswith("backbone.")}
        missing = net.load_state_dict(state, strict=False).missing_keys
        if missing:
            raise ValueError(f"weights are missing in {path}: {missing[:5]}")
    return {k: v.clone() for k, v in net.state_dict().items()}
