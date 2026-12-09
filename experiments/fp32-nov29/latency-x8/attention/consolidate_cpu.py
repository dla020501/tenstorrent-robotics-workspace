"""Cross-check the current CPU thread sweep against the identically hashed ABBA inputs."""
import csv
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
summary=json.loads((root/'summary.json').read_text()); results=[]; all_samples=[]
for n in [4,8,16,32]:
    document=json.loads((root/f'cpu-current/cpu-scaling-{n}.json').read_text())
    raw=list(csv.DictReader((root/f'cpu-current/cpu-scaling-{n}.csv').open())); assert len(raw)==152
    assert document['intraop']==n and document['interop']==1 and document['cpus']==list(range(n))
    for r in document['rows']:
        source=next(s for s in summary['rows'] if s['sequence']==r['sequence'])
        assert source['input_sha256']==r['bf16_input_hash'] and 'aten::_scaled_dot_product_flash_attention_for_cpu' in r['dispatch']
        vals=[int(a['duration_ns'])/1e6 for a in raw if a['phase']=='sample' and int(a['sequence'])==r['sequence']];assert len(vals)==64
        assert np.allclose(np.percentile(vals,[50,95]),[r['p50_ms'],r['p95_ms']],rtol=1e-12)
        item=dict(r)
        for w in [1,8]:
            for m in ['tt_resident','tt_host_roundtrip']:item[f'cpu_p50_over_x{w}_{m}']=r['p50_ms']/source[f'x{w}_{m}_p50_ms']
        results.append(item)
    all_samples.extend(raw)
output=dict(description='Current matching CPU-only full-core controls on same host after the A/B/B/A device runs. Endpoints S64/S2048. Each run locked with /tmp/tt-latency-fullcpu.lock. CPU affinity physical cores 0...T-1, one HW thread per physical core; original paired four-thread timeseries CPU set 56...59. CPU BF16 default flash SDPA, identical Q/K/V (hashes validated); 12 warm + 64 timed per shape per thread count.',torch=document['torch'],rows=results,measured=512,warmup=96)
(root/'cpu-current.json').write_text(json.dumps(output,indent=2)+'\n')
with (root/'cpu-current.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(all_samples[0]));w.writeheader();w.writerows(all_samples)
print([(r['threads'],r['sequence'],round(r['p50_ms'],6),round(r['p95_ms'],6)) for r in results])
