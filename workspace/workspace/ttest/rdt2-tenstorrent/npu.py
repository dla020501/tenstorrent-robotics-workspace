"""Single-observation RDT2-FM inference on a Tenstorrent Blackhole."""

import math

import torch
import ttnn


class TensorOps:
    def __init__(self, device):
        self.device = device
        self.kernel = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def upload(self, x):
        return ttnn.from_torch(
            x.detach().float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
        )

    def linear(self, x, weight, bias=None):
        return ttnn.linear(x, weight, bias=bias, compute_kernel_config=self.kernel)

    def norm(self, x, weight, eps):
        # The fused RMSNorm reduces precision internally on this TTNN release.
        squares = ttnn.sum(x * x, dim=-1, keepdim=True, compute_kernel_config=self.kernel)
        return x * ttnn.rsqrt(squares * (1.0 / x.shape[-1]) + eps) * weight

    def attention(self, q, k, v, mask=None):
        # q/k/v are [1, heads, tokens, head_dim]. Adjacent query heads share K/V.
        repeats = q.shape[1] // k.shape[1]
        if repeats > 1:
            k = ttnn.repeat_interleave(k, repeats, dim=1)
            v = ttnn.repeat_interleave(v, repeats, dim=1)
        scores = ttnn.matmul(q, ttnn.transpose(k, -2, -1), compute_kernel_config=self.kernel)
        scores = scores * (q.shape[-1] ** -0.5)
        if mask is not None:
            scores = scores + mask
        exp = ttnn.exp(scores - ttnn.max(scores, dim=-1, keepdim=True))
        total = ttnn.sum(exp, dim=-1, keepdim=True, compute_kernel_config=self.kernel)
        probs = exp * ttnn.reciprocal(total)
        context = ttnn.matmul(probs, v, compute_kernel_config=self.kernel)
        return ttnn.reshape(ttnn.transpose(context, 1, 2), (q.shape[2], q.shape[1] * v.shape[-1]))


def heads(x, count):
    return ttnn.transpose(ttnn.reshape(x, (1, x.shape[0], count, x.shape[-1] // count)), 1, 2)


class ActionExpert:
    def __init__(self, ops, weights, config):
        self.ops = ops
        self.config = config
        self.width = config["rdt"]["hidden_size"]
        self.weights = {}
        for name, value in weights.items():
            if any(s in name for s in (".cond_norm.", ".cross_attn.wkv.", ".cross_attn.norm_k.")):
                continue  # External Qwen K/V bypass these projections in the published expert.
            if name.endswith(".attn.wq.weight"):
                # Upstream interleaves K,V by coordinate, not by head.
                kv = weights[name.replace(".wq.", ".wkv.")]
                value = torch.cat([value, kv[::2], kv[1::2]])
            if name.endswith(".attn.wkv.weight"):
                continue
            if value.ndim == 2:
                value = value.T
            else:
                value = value.reshape(-1, value.shape[-1])
            self.weights[name] = ops.upload(value)

    def linear(self, x, name):
        return self.ops.linear(x, self.weights[name + ".weight"], self.weights.get(name + ".bias"))

    def norm(self, x, name):
        return self.ops.norm(x, self.weights[name + ".weight"], self.config["rdt"]["norm_eps"])

    def adapt(self, x, name):
        x = ttnn.silu(self.linear(x, name + ".0"))
        x = ttnn.silu(self.linear(x, name + ".2"))
        return self.linear(x, name + ".4")

    def modulate(self, x, name, modulation, start):
        shift = modulation[:, start : start + self.width]
        scale = modulation[:, start + self.width : start + 2 * self.width]
        return self.norm(x, name) * (scale + 1.0) + shift

    def velocity(self, action, state, time_features, cache, mask):
        cfg = self.config["rdt"]
        d = self.width
        t = self.linear(
            ttnn.silu(self.linear(time_features, "model.t_embedder.mlp.0")), "model.t_embedder.mlp.2"
        )
        cond = ttnn.silu(ttnn.concat([t, state], dim=-1))
        x = self.adapt(action, "act_adaptor")
        x = ttnn.concat([x, self.weights["model.register_tokens"]], dim=0) + self.weights["model.x_pos_emb"]
        for i, (ck, cv) in enumerate(cache):
            base = f"model.blocks.{i}."
            mods = self.linear(cond, base + "adaLN_modulation.1")
            u = self.modulate(x, base + "attn_norm", mods, 0)
            packed = self.linear(u, base + "attn.wq")
            q = self.norm(heads(packed[:, :d], cfg["num_heads"]), base + "attn.norm_q")
            kv_dim = (packed.shape[-1] - d) // 2
            k = self.norm(heads(packed[:, d : d + kv_dim], cfg["num_kv_heads"]), base + "attn.norm_k")
            v = heads(packed[:, d + kv_dim :], cfg["num_kv_heads"])
            u = self.ops.attention(q, k, v)
            x = x + mods[:, 2 * d : 3 * d] * self.linear(u, base + "attn.wo")
            u = self.modulate(x, base + "cross_norm", mods, 3 * d)
            q = self.norm(
                heads(self.linear(u, base + "cross_attn.wq"), cfg["num_heads"]), base + "cross_attn.norm_q"
            )
            u = self.ops.attention(q, ck, cv, mask)
            x = x + mods[:, 5 * d : 6 * d] * self.linear(u, base + "cross_attn.wo")
            u = self.modulate(x, base + "ffn_norm", mods, 6 * d)
            u = ttnn.silu(self.linear(u, base + "ffn.w1")) * self.linear(u, base + "ffn.w3")
            x = x + mods[:, 8 * d : 9 * d] * self.linear(u, base + "ffn.w2")
        base = "model.final_layer."
        mods = self.linear(cond, base + "adaLN_modulation.1")
        x = self.modulate(x, base + "ffn_norm", mods, 0)
        x = self.linear(ttnn.silu(self.linear(x, base + "ffn.fc1")), base + "ffn.fc2")
        return x[: self.config["pred_horizon"], :]

    def predict_action(self, state, noise, cache, valid_tokens):
        """State [1,1,20], noise [1,24,20], device K/V per selected VLM layer."""
        assert tuple(state.shape) == (1, 1, self.config["state_dim"])
        assert tuple(noise.shape) == (1, self.config["pred_horizon"], self.config["action_dim"])
        assert len(cache) == self.config["rdt"]["depth"]
        assert valid_tokens.ndim == 2 and valid_tokens.shape[0] == 1 and valid_tokens.any()
        assert all(
            tuple(k.shape)
            == tuple(v.shape)
            == (
                1,
                self.config["rdt"]["num_kv_heads"],
                valid_tokens.shape[1],
                self.width // self.config["rdt"]["num_heads"],
            )
            for k, v in cache
        )
        mask = self.ops.upload(
            torch.zeros_like(valid_tokens, dtype=torch.float).masked_fill(~valid_tokens, -torch.inf)
        )
        state = self.adapt(self.ops.upload(state[0]), "state_adaptor") + self.weights["model.state_pos_emb"]
        action = self.ops.upload(noise[0])
        steps = self.config["noise_scheduler"]["num_inference_timesteps"]
        freq = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
        for i in range(steps):
            phase = freq * (i / steps)
            time_features = self.ops.upload(torch.cat([phase.cos(), phase.sin()])[None])
            action = action + self.velocity(action, state, time_features, cache, mask) * (1.0 / steps)
        return ttnn.to_torch(action).unsqueeze(0)
