import hashlib
import json
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
files=['README.md','bench.py','verified_run.py','run_matrix.sh','report.py','pack.py','summary.json','hardware-identity.json','comparison.csv','measurements.json','measurements-x1.json','link-proof.json','samples.csv','per-trial.csv','prior-cpu32-comparison.json','wheel-download.json','matrix.log']
for t in ['A1-x8','B1-x1','B2-x1','A2-x8']:
    files.extend(t+'/'+f for f in ['bench.py','bench.log','proof.json','measurements.json','samples.csv'])
files.extend(p.relative_to(root).as_posix() for p in (root/'prior-cpu32').glob('*') if p.is_file())
zip_path=root/'attention-x8.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for k in sorted(files): z.write(root/k,k)
    z.writestr('SHA256SUMS.txt',''.join(f'{hashlib.sha256((root/k).read_bytes()).hexdigest()}  {k}\n' for k in sorted(files)))
with zipfile.ZipFile(zip_path) as z:
    assert z.testzip() is None and len(z.namelist())==len(files)+1
out=dict(file=zip_path.name,bytes=zip_path.stat().st_size,sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),files=len(files)+1)
(root/'downloads.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
