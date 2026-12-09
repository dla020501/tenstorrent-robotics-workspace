"""Lossless checkpoint layout mapping for RDT2 and native TTML projections."""
import torch


def to_ttml_layout(name, value, kv_heads, head_dim):
    shape = value.shape
    if name.endswith('attn.wkv.weight'):
        assert shape[0] == 2 * kv_heads * head_dim
        # Upstream: [head, head_dim, K/V, input]. TTML: [K/V, head,
        # head_dim, input]. A plain concat/split would silently mix K and V.
        value = value.reshape(kv_heads, head_dim, 2, shape[1]).permute(2, 0, 1, 3).reshape(shape)
    assert 1 <= value.ndim <= 4, (name, shape)
    return value.reshape((1,) * (4 - value.ndim) + tuple(value.shape)).contiguous()


def from_ttml_layout(name, value, original_shape, kv_heads, head_dim):
    value = value.reshape(original_shape)
    if name.endswith('attn.wkv.weight'):
        value = value.reshape(2, kv_heads, head_dim, original_shape[1]).permute(1, 2, 0, 3).reshape(original_shape)
    return value.contiguous()


def verify_layouts(checkpoint, config):
    heads = config['rdt']['num_kv_heads']
    head_dim = config['rdt']['hidden_size'] // config['rdt']['num_heads']
    reordered = []
    elements = 0
    for name, value in checkpoint.items():
        native = to_ttml_layout(name, value, heads, head_dim)
        restored = from_ttml_layout(name, native, value.shape, heads, head_dim)
        assert torch.equal(value, restored), name
        elements += value.numel()
        if name.endswith('attn.wkv.weight'):
            # Also prove actual projected K/V head values, rather than relying
            # only on two inverse permutations agreeing with one another.
            x = torch.arange(value.shape[1], dtype=torch.float32).reshape(1, -1) / value.shape[1]
            upstream = torch.nn.functional.linear(x, value.float()).reshape(1, heads, head_dim, 2)
            projected = torch.nn.functional.linear(x, native[0, 0].float())
            k, v = projected.chunk(2, dim=-1)
            torch.testing.assert_close(k.reshape(1, heads, head_dim), upstream[..., 0], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(v.reshape(1, heads, head_dim), upstream[..., 1], atol=2e-5, rtol=2e-5)
            reordered.append(name)
    return {'parameter_elements': elements, 'round_trip_exact': True,
            'interleaved_kv_projection_checks': reordered}
