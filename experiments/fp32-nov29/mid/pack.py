from pathlib import Path
import json,hashlib,zipfile
root=Path(__file__).resolve().parent
def z(name,files):
 p=root/name
 with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as zz:
  for f in sorted(set(files)):zz.write(f,f.relative_to(root))
 with zipfile.ZipFile(p) as zz:assert zz.testzip() is None
 with p.open('rb') as fd:h=hashlib.file_digest(fd,'sha256').hexdigest()
 return dict(path=name,bytes=p.stat().st_size,sha256=h)
def main():
 src=[*root.glob('*.py'),*root.glob('*.sh'),*(root/'native').glob('*.py'),*(root/'decplm_mujoco').glob('*.py'),root/'README.md',root/'native-port.patch']
 raw=[*root.glob('*.json'),*root.glob('*.csv'),*(root/'data').glob('*.pt'),*(root/'native_runs').glob('*.json'),*(root/'author_runs').glob('*.json'),*(root/'author_runs').glob('*.csv'),*(root/'author_runs').glob('*.log'),*(root/'logs').glob('*.log'),*(root/'logs').glob('*.mlir'),root/'logs/preflight.txt',*(root/'logs/kernels-strict-xla').glob('*'),*(root/'diagnostic').glob('*.mlir'),root/'media/index.json']
 tr=[*(root/'native_runs').glob('*.npz'),*(root/'author_runs').glob('*.npz')]
 out={tag:z('mapush-fp32-'+tag+'.zip',files) for tag,files in [('source',src),('evidence',[x for x in raw if x.name!='downloads.json']),('trajectories',tr)]}
 (root/'downloads.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
