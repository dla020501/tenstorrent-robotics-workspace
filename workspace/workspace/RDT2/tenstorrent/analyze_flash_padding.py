"""CPU-only padding-invariance audit on actual pretrained FM SDPA operands.

Appending masked zero keys leaves the mathematical attention unchanged. The
original CPU Flash and Math comparisons remain separate; no gate is waived.
"""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/backward_sites')
    sites = torch.load(root/'sites.pt', weights_only=True, map_location='cpu')
    header = Path(torch.__file__).parent/'include/ATen/cpu/vec/vec512/vec512_float.h'
    text = header.read_text()
    assert 'Vectorized<float> fexp_u20()' in text and '0.00010703434948458272f' in text
    c0 = torch.tensor(0.00010703434948458272, dtype=torch.float32)
    bits = (float(2**23)*(-c0) + float(127*2**23)).to(torch.int32)
    report = {'npu_executions': 0, 'torch_version': torch.__version__, 'torch_commit': torch.version.git_version,
              'cpu_capability': torch.backends.cpu.get_cpu_capability(),
              'source_header': str(header), 'source_header_sha256': hashlib.sha256(header.read_bytes()).hexdigest(),
              'source_derived_fexp_at_zero': bits.view(torch.float32).item(), 'cases': []}
    for site in sites:
        if site['kind'] != 'sdpa':
            continue
        q,k,v = [value.detach().requires_grad_() for value in site['inputs']]
        padded = (k.shape[-2]+31)//32*32
        mask = (torch.arange(padded) < k.shape[-2]).reshape(1,1,1,padded)
        record = {'fixture': site['fixture'], 'site': site['site'], 'key_lengths': [k.shape[-2],padded], 'backends': {}}
        for name, backend in [('flash',SDPBackend.FLASH_ATTENTION), ('math',SDPBackend.MATH)]:
            with sdpa_kernel(backend):
                original = torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1))
                kp = torch.nn.functional.pad(k,(0,0,0,padded-k.shape[-2])).repeat_interleave(2,1)
                vp = torch.nn.functional.pad(v,(0,0,0,padded-v.shape[-2])).repeat_interleave(2,1)
                appended = torch.nn.functional.scaled_dot_product_attention(q,kp,vp,attn_mask=mask)
            original_grads = torch.autograd.grad(original,(q,k,v),site['seed'])
            appended_grads = torch.autograd.grad(appended,(q,k,v),site['seed'])
            record['backends'][name] = {key: ((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-12)).item()
                for key,a,b in zip(['forward','q','k','v'],[appended,*appended_grads],[original,*original_grads])}
        report['cases'].append(record)
    (root/'padding_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
