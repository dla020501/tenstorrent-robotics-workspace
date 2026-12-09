"""Build independently downloadable source, data and full trajectory bundles; validate each ZIP."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json
root=Path(__file__).resolve().parent

def write_archive(dst,files):
    with ZipFile(root/dst,'w',ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(set(files)):z.write(p,p.relative_to(root))
        for d in ('tmp','cache','logs','data','native_runs','author_runs','author_videos','media'):
            z.writestr(d+'/','')
    with ZipFile(root/dst) as z:assert z.testzip() is None
    p=root/dst
    return dict(path=dst,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),file_count=len(set(files)))

def create():
    code=[*root.glob('*.py'),*root.glob('*.sh'),*(root/'native').glob('*.py'),*(root/'decplm_mujoco').glob('*.py'),root/'native-port.patch',root/'REPRODUCE.md']
    detail=[*root.glob('*.json'),*root.glob('*.csv'),*(root/'data').glob('*.pt'),*(root/'native_runs').glob('*.json'),*(root/'author_runs').glob('*.json'),
            *(root/'author_runs').glob('*.log'),*(root/'logs').glob('*.mlir'),*(root/'logs').glob('*.log'),root/'logs/preflight.txt',
            *(root/'diagnostic').glob('*.json'),*(root/'diagnostic/standard').glob('*.log'),*(root/'diagnostic/standard').glob('*.mlir')]
    detail=[p for p in detail if p.name!='downloads.json']
    physics=[*(root/'native_runs').glob('*.npz'),*(root/'author_runs').glob('*.npz')]
    source=write_archive('mapush-resident-source.zip',code)
    from verify_source_archive import verify
    verify()
    info=dict(source=source,measurements=write_archive('mapush-resident-data.zip',detail+[root/'source-smoke.json']),
              trajectories=write_archive('mapush-resident-trajectories.zip',physics))
    (root/'downloads.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':create()
