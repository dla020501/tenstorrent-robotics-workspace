"""Apply verified-form exact reductions and outer products to actual batch16 graphs."""
import shutil
from pathlib import Path
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from . import mujoco_exact_linear_graph_export as exact
from . import mujoco_sfpu_search_graph_export as search
from . import mujoco_batch16_outer_dot_transform as outer


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-solver-opt-v1'
    if folder.exists():raise FileExistsError('Preserve batch16 graph attempt')
    sources={str(Path(__file__)):digest(__file__)}
    for module in (exact,search,outer):sources[str(Path(module.__file__))]=digest(module.__file__)
    for name in ('batch16-constraints-v1','batch16-newton-v1'):
        for kind in ('reference','export'):
            p=root/name/f'{kind}.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);sources.update(a['sources_sha256']);sources[str(p)]=digest(p)
    records={}
    for name in ('constraints','linear','search'):
        old=root/('batch16-constraints-v1' if name=='constraints' else 'batch16-newton-v1')/name/'codegen/graph_0';new=folder/name/'codegen/graph_0'
        for p in old.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:sources[str(p)]=digest(p)
        code,changes=(search if name=='search' else exact).transform((old/'main.py').read_text())
        assert len(changes)=={'constraints':3,'linear':5,'search':21}[name],(name,len(changes))
        records[name]=changes
        if name=='linear':code,records['outer']=outer.transform(code)
        shutil.copytree(old,new,ignore=shutil.ignore_patterns('__pycache__'));(new/'main.py').write_text(code)
    write_json(folder/'export.json',dict(passed=True,sources_sha256=sources,outputs_sha256={str(p):digest(p) for p in folder.rglob('*') if p.is_file()},replacements=records,batch_size=16,native_verified=False,checked_at=now()))
    print('BATCH16_SOLVER_OPT_EXPORT', {k:len(v) for k,v in records.items()})

if __name__=='__main__':main()
