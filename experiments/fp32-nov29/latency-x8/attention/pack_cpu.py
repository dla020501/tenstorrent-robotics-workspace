from pathlib import Path
import hashlib
import json
import zipfile
root=Path(__file__).resolve().parent
summary=json.loads((root/'cpu-current.json').read_text()); rows=summary['rows']
doc=['# CPU full-core causal SDPA control', '', 'Measured after the four interleaved Gen5 x8 and x1 TTNN trials. The CPU benchmark takes the exact same BF16 input bytes as both Blackhole chips. CPU p50 / p95 use 64 observations following 12 warmup calls, for each thread count and shape. Threads are confined to distinct physical cores 0 through T-1 on the same EPYC 9354P. PyTorch 2.14.1+cpu emitted the CPU Flash SDPA operation for every shape. Shares the CPU benchmark lock with native simulator workloads.', '', '|CPU threads|Tokens|CPU p50 ms|CPU p95 ms|CPU p50 / x8 TT resident|CPU p50 / x8 TT host roundtrip|','|---:|---:|---:|---:|---:|---:|']
for r in rows:doc.append(f"|{r['threads']}|{r['sequence']}|{r['p50_ms']:.5f}|{r['p95_ms']:.5f}|{r['cpu_p50_over_x8_tt_resident']:.3f}|{r['cpu_p50_over_x8_tt_host_roundtrip']:.3f}|")
doc+=['','The ABBA archive contains the older 32T comparison, plus directly interleaved 4-thread CPU timings on cores 56–59. This independent matched-dtype sweep reports the repeat 4/8/16/32-thread trials. CPU-only trials have no TT link assignment. `cpu-current.json` includes ratios against x8 and x1, and `cpu-current.csv` contains every raw observation. Run `cpu-current/run.sh`, `python consolidate_cpu.py`, then `python pack_cpu.py` after the device matrix. The ZIP contains both chip measurements needed to reconstruct these ratios.']
(root/'cpu-current.md').write_text('\n'.join(doc)+'\n')
files=['cpu-current.md','cpu-current.json','cpu-current.csv','consolidate_cpu.py','pack_cpu.py','summary.json'] + [p.relative_to(root).as_posix() for p in sorted((root/'cpu-current').glob('*')) if p.is_file()]
zip_path=root/'attention-x8-cpu-scaling.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for f in files:z.write(root/f,f)
    z.writestr('SHA256SUMS.txt',''.join(f'{hashlib.sha256((root/f).read_bytes()).hexdigest()}  {f}\n' for f in files))
with zipfile.ZipFile(zip_path) as z: assert z.testzip() is None
out=dict(file=zip_path.name,bytes=zip_path.stat().st_size,sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),files=len(files)+1)
(root/'cpu-downloads.json').write_text(json.dumps(out,indent=2)+'\n'); print(out)
