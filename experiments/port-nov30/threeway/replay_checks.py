from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import subprocess,json,hashlib
base=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist/code/native')
py='/opt/venvs/metal/bin/python'
with TemporaryDirectory() as t:
 d=Path(t)
 for file in ('eight-policies.zip',*(p.name for p in sorted(base.glob('eight-inputs-*.zip')))):
  with ZipFile(base/file) as z:z.extractall(t)
 m=json.loads((d/'fixture-sha256.json').read_text());assert all(hashlib.sha256((d/k).read_bytes()).hexdigest()==v for k,v in m.items())
 for n in ['humanvla','groot','dreamvla','edgevla','smolvla','dexvla','divla']:
  subprocess.run([py,'compare.py',n,'cpu'],cwd=t,check=True,capture_output=True)
  report=json.loads((d/'results'/f'{n}-cpu.json').read_text())
  assert report['against_original_forward']['max']<1e-4,(n,report)
 print('Independent seven CPU readout fixtures verified',len(m),'input file hashes')
with TemporaryDirectory() as t:
 with ZipFile(base/'three-heads.zip') as z:z.extractall(t)
 subprocess.run([py,'verify_cpu.py'],cwd=t,check=True)
