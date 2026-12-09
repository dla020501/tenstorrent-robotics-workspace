"""TTNN image encoder and causal prefill for the K/V consumed by RDT2-FM."""

import torch
import ttnn
from PIL import Image

from npu import heads


def prepare_observation(processor, left, right, instruction):
    left, right = left.convert("RGB"), right.convert("RGB")
    assert left.height == right.height
    image = Image.new("RGB", (left.width + right.width, left.height))
    image.paste(left)
    image.paste(right, (left.width, 0))
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=False)
    return processor(
        text=[prompt + "<|im_start|>assistant\n<|quad_start|>"],
        images=[image],
        padding=True,
        return_tensors="pt",
    )


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = ttnn.concat([ttnn.neg(x[..., half:]), x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class VisionLanguageEncoder:
    """Stream each pretrained layer's weights to a single device during prefill."""

    def __init__(self, ops, qwen):
        self.ops = ops
        self.qwen = qwen

    def linear(self, x, layer):
        weight = self.ops.upload(layer.weight.flatten(1).T)
        bias = None if layer.bias is None else self.ops.upload(layer.bias[None])
        return self.ops.linear(x, weight, bias)

    def norm(self, x, layer):
        return self.ops.norm(x, self.ops.upload(layer.weight[None]), layer.variance_epsilon)

    def mlp(self, x, mlp):
        gate = ttnn.silu(self.linear(x, mlp.gate_proj))
        return self.linear(gate * self.linear(x, mlp.up_proj), mlp.down_proj)

    def vision(self, patches, grid):
        tower = self.qwen.visual
        assert grid.shape == (1, 3) and grid[0, 0] == 1
        x = self.linear(self.ops.upload(patches), tower.patch_embed.proj)
        angles = tower.rot_pos_emb(grid)
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = self.ops.upload(angles.cos()), self.ops.upload(angles.sin())
        # Keep HF's merge-group order throughout. Map its window membership back
        # to that order so the merger can emit image tokens directly.
        order, offsets = tower.get_window_index(grid)
        lengths = torch.tensor(offsets).diff() // tower.spatial_merge_unit
        group_ids = torch.arange(len(lengths)).repeat_interleave(lengths)
        windows = group_ids[order.argsort()].repeat_interleave(tower.spatial_merge_unit)
        window_mask = torch.zeros(len(windows), len(windows)).masked_fill(
            windows[:, None] != windows, -torch.inf
        )
        mask = self.ops.upload(window_mask)
        for i, layer in enumerate(tower.blocks):
            u = self.norm(x, layer.norm1)
            packed = self.linear(u, layer.attn.qkv)
            d = x.shape[-1]
            q, k, v = [heads(packed[:, j * d : (j + 1) * d], layer.attn.num_heads) for j in range(3)]
            u = self.ops.attention(
                rotate(q, cos, sin),
                rotate(k, cos, sin),
                v,
                None if i in tower.fullatt_block_indexes else mask,
            )
            x = x + self.linear(u, layer.attn.proj)
            x = x + self.mlp(self.norm(x, layer.norm2), layer.mlp)
        merger = tower.merger
        x = ttnn.reshape(self.norm(x, merger.ln_q), (-1, merger.hidden_size))
        return self.linear(ttnn.gelu(self.linear(x, merger.mlp[0])), merger.mlp[2])

    def encode(self, inputs, selected_layers):
        """Return post-mRoPE keys and unrotated values in upstream cache order."""
        ids, grid = inputs.input_ids, inputs.image_grid_thw
        assert ids.shape[0] == 1 and inputs.attention_mask.all()
        image = self.vision(inputs.pixel_values, grid)
        slots = torch.where(ids[0] == self.qwen.config.image_token_id)[0]
        start, end = int(slots[0]), int(slots[-1]) + 1
        assert len(slots) == end - start == image.shape[0]
        token_ids = ttnn.from_torch(
            ids.int(), dtype=ttnn.uint32, device=self.ops.device, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        table = ttnn.from_torch(
            self.qwen.model.embed_tokens.weight.detach().to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            device=self.ops.device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        text = ttnn.embedding(token_ids, table, layout=ttnn.TILE_LAYOUT)
        text = ttnn.reshape(ttnn.typecast(text, ttnn.float32), (ids.shape[1], self.qwen.config.hidden_size))
        x = ttnn.concat([text[:start], image, text[end:]], dim=0)
        positions, _ = self.qwen.get_rope_index(ids, grid, attention_mask=inputs.attention_mask)
        coords = self.qwen.model.rotary_emb(torch.empty(0), positions)
        sections = self.qwen.config.rope_scaling["mrope_section"] * 2
        cos, sin = [
            self.ops.upload(
                torch.cat([chunk[i % 3] for i, chunk in enumerate(c.split(sections, dim=-1))], dim=-1)
            )
            for c in coords
        ]
        mask = self.ops.upload(torch.full((ids.shape[1], ids.shape[1]), -torch.inf).triu(1))
        cache = []
        for i in range(max(selected_layers) + 1):
            layer = self.qwen.model.layers[i]
            attn = layer.self_attn
            u = self.norm(x, layer.input_layernorm)
            projections = [attn.q_proj, attn.k_proj, attn.v_proj]
            w = self.ops.upload(torch.cat([p.weight for p in projections]).T)
            bias = self.ops.upload(torch.cat([p.bias for p in projections])[None])
            packed = self.ops.linear(u, w, bias)
            d = attn.q_proj.out_features
            kv = attn.k_proj.out_features
            k = rotate(heads(packed[:, d : d + kv], attn.num_key_value_heads), cos, sin)
            v = heads(packed[:, d + kv :], attn.num_key_value_heads)
            cache.append((k, v))
            # The FM checkpoint consumes only layers 0..13; higher layers and
            # everything after the last K/V projection cannot influence actions.
            if i < max(selected_layers):
                q = rotate(heads(packed[:, :d], attn.num_heads), cos, sin)
                x = x + self.linear(self.ops.attention(q, k, v, mask), attn.o_proj)
                x = x + self.mlp(self.norm(x, layer.post_attention_layernorm), layer.mlp)
        return [cache[i] for i in selected_layers]
