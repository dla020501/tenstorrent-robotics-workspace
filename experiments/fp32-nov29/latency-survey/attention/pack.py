import hashlib
import json
import zipfile
from pathlib import Path

root=Path(__file__).resolve().parent
keep=['README.md','summary.json','measurements.json','samples.csv','timing-table.csv','device-zones.csv','bench.py','run.sh','bench.log','cpu_dispatch.py','cpu-dispatch.log','cpu-dispatch.json','cpu_scaling.py','cpu_scaling.sh','cpu-scaling.log','cpu-scaling.json','aggregate.py','pack.py','profile-64.log','realtime.py','realtime.sh','realtime.json','realtime.log','bundle_profiler.sh','bundle-environment.sh','bundle_identity.py','bundle-identity.json','bundle-identity.log','wheel-download.json']
for s in [64,256,1024,2048]:
    keep.extend([f'profile-bundle-{s}.log',f'bundle-profiles/S{s}/.logs/profile_log_device.csv'])
for n in [8,16,32]:keep.extend([f'cpu-scaling-{n}.csv',f'cpu-scaling-{n}.json'])
keep=sorted(keep)
archive=root/'attention-latency.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for k in keep:z.write(root/k,k)
    z.writestr('SHA256SUMS.txt',''.join(f'{hashlib.sha256((root/k).read_bytes()).hexdigest()}  {k}\n' for k in keep))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(keep)+1
meta=dict(file=archive.name,bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(keep)+1)
(root/'downloads.json').write_text(json.dumps(meta,indent=2)+'\n')
print(meta)
