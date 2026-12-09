"""Replace three constraint sum trees without changing FP32 addition order."""
import shutil
from pathlib import Path
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_exact_linear_graph_export import transform


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'constraint-exact-v1'
    if folder.exists():raise FileExistsError('Preserve experiment')
    p=root/'exact-sfpu-reduce-v2/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256'])
    from . import mujoco_exact_linear_graph_export as exporter
    sources={**proof['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__),str(Path(exporter.__file__)):digest(exporter.__file__)}
    old=root/'batch-constraints-v2/constraints/codegen/graph_0';new=folder/'codegen/graph_0'
    for p in old.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:sources[str(p)]=digest(p)
    code,records=transform((old/'main.py').read_text());assert sorted((r['rows'],r['width']) for r in records)==[(768,64),(768,64),(912,64)]
    shutil.copytree(old,new,ignore=shutil.ignore_patterns('__pycache__'));(new/'main.py').write_text(code)
    outputs={str(p):digest(p) for p in new.rglob('*') if p.is_file()}
    assert transform((old/'main.py').read_text())==(code,records)
    write_json(folder/'export.json',dict(passed=True,sources_sha256=sources,outputs_sha256=outputs,replacements=records,checked_at=now(),native_verified=False));print('CONSTRAINT_EXACT_EXPORT',len(records))

if __name__=='__main__':main()
