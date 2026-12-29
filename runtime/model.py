"""Read BF16 Qwen2.5 blocks and compute the retained prefix in FP32."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

if __package__:
    from .panel import LANGS
else:
    from panel import LANGS

ROOT = Path(__file__).resolve().parent


def filemap(directory):
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        if any(
            Path(part).name != part or not part.endswith(".safetensors")
            for part in mapping.values()
        ):
            raise ValueError("Expected local safetensors files")
        return mapping
    with safe_open(str(directory / "model.safetensors"), framework="pt") as f:
        return dict.fromkeys(f.keys(), "model.safetensors")


class Model:
    """Shared configuration, rotary embeddings and decoder weights."""

    def __init__(self, key, depth=None, source_dir=None):
        self.path = Path(source_dir) if source_dir is not None else ROOT / "raw" / key
        config = json.loads((self.path / "config.json").read_text())
        if (
            config["model_type"] != "qwen2"
            or config["hidden_act"] != "silu"
            or config.get("rope_scaling")
            or config.get("use_sliding_window")
        ):
            raise ValueError("Expected a supported Qwen2.5-Instruct configuration")
        self.total = config["num_hidden_layers"]
        self.L = self.total if depth is None else depth
        if (
            not 0 < self.L <= self.total
            or config.get("retained_layers", self.L) != self.L
        ):
            raise ValueError("Depth does not match checkpoint")
        self.H = config["num_attention_heads"]
        self.K = config["num_key_value_heads"]
        self.D = config["hidden_size"]
        self.d = config.get("head_dim", self.D // self.H)
        self.scale = self.d**-0.5
        self.eps = config["rms_norm_eps"]
        self.tied = config["tie_word_embeddings"]
        theta = 1.0 / (
            config["rope_theta"] ** (torch.arange(0, self.d, 2).float() / self.d)
        )
        angles = torch.outer(torch.arange(192).float(), theta)[None, :, None]
        self.c, self.s = angles.cos(), angles.sin()
        self.files = filemap(self.path)
        self.ws = [None] * self.L

    def read(self, name):
        with safe_open(str(self.path / self.files[name]), framework="pt") as f:
            return f.get_tensor(name)

    def block(self, i, cast):
        prefix = f"model.layers.{i}."
        groups = defaultdict(list)
        for name, part in self.files.items():
            if name.startswith(prefix):
                groups[part].append(name)
        result = {}
        for part, names in groups.items():
            with safe_open(str(self.path / part), framework="pt") as f:
                for name in names:
                    field = (
                        name[len(prefix) :]
                        .replace("self_attn.", "")
                        .removesuffix(".weight")
                    )
                    tensor = f.get_tensor(name)
                    result[field] = tensor.float() if cast else tensor
        if len(result) != 12:
            raise ValueError(f"Incomplete block {i}")
        return result

    def norm(self, x, w):
        return (
            x
            if w is None
            else x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * w
        )


class Runtime(Model):
    """Map only the selected blocks. Reuse a single FP32 scratch block."""

    def __init__(self, key, depth, directory, source_dir=None):
        super().__init__(key, depth, source_dir)
        self.E = self.read("model.embed_tokens.weight")
        self.blocks = [self.block(i, cast=False) for i in range(self.L)]
        self.params = self.E.numel() + sum(
            t.numel() for layer in self.blocks for t in layer.values()
        )
        with np.load(directory / f"{key}_heads.npz", allow_pickle=False) as h:
            idx = depth - 1
            if "retained_depth" in h:
                if int(h["retained_depth"]) != depth:
                    raise ValueError("Exported readout does not match retained blocks")
                idx = 0
            self.w = torch.from_numpy(h["delta_w"][idx].copy()).double()
            self.b = torch.from_numpy(h["delta_b"][idx].copy()).double()
        if self.w.shape != (self.D,) or self.b.shape != (len(LANGS),):
            raise ValueError("Incompatible head dimensions")
        self.params += self.w.numel() + self.b.numel()
        self.scratch = {
            n: torch.empty_like(z, dtype=torch.float32)
            for n, z in self.blocks[0].items()
        }

    @torch.inference_mode()
    def score(self, ids, language):
        x = self.E[ids].float()
        for layer in self.blocks:
            for name, src in layer.items():
                self.scratch[name].copy_(src)
            x = self.step(x)
        return (
            torch.dot(x[0, -1].double(), self.w) + self.b[LANGS.index(language)]
        ).item()

    def step(self, x):
        w = self.scratch
        b, t = x.shape[:2]
        h = self.norm(x, w["input_layernorm"])

        def project(name, heads):
            z = F.linear(h, w[name + "_proj"], w.get(name + "_proj.bias"))
            return z.view(b, t, heads, self.d)

        q, k, v = project("q", self.H), project("k", self.K), project("v", self.K)

        def rotate(a):
            r, z = a.chunk(2, -1)
            c, s = self.c[:, :t], self.s[:, :t]
            return torch.cat([r * c - z * s, r * s + z * c], -1)

        a = F.scaled_dot_product_attention(
            rotate(q).transpose(1, 2),
            rotate(k).repeat_interleave(self.H // self.K, 2).transpose(1, 2),
            v.repeat_interleave(self.H // self.K, 2).transpose(1, 2),
            is_causal=True,
        )
        x = x + F.linear(a.transpose(1, 2).reshape(b, t, -1), w["o_proj"])
        h = self.norm(x, w["post_attention_layernorm"])
        gate = F.silu(F.linear(h, w["mlp.gate_proj"]))
        return x + F.linear(gate * F.linear(h, w["mlp.up_proj"]), w["mlp.down_proj"])
