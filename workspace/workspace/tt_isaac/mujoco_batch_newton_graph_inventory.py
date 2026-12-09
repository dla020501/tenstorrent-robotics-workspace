"""Static generated graph inventory; call counts are not runtime kernel timings."""
import ast
from collections import Counter
from pathlib import Path
from .storage import DATA, write_json, now
from .decplm_parameter_world import digest


def main():
    root=DATA/'decplm/mujoco-adaptive';path=root/'batch-newton-opt2-v1/graph-inventory.json'
    if path.exists():raise FileExistsError('Preserve graph inventory')
    sources={str(Path(__file__)):digest(__file__)};records=[]
    for level,folder in [(0,'batch-newton-v1'),(2,'batch-newton-opt2-v1')]:
        for name in ('linear','search'):
            p=root/folder/name/'codegen/graph_0/main.py';tree=ast.parse(p.read_text());sources[str(p)]=digest(p)
            body=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main')
            calls=Counter(n.func.attr for n in ast.walk(body) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='ttnn')
            records.append(dict(optimization_level=level,program=name,direct_ttnn_calls=dict(sorted(calls.items())),total=sum(calls.values())))
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,scope='Static direct Python ttnn calls, includes configuration constructors; not runtime kernel counts or isolated timing',checked_at=now()))


if __name__=='__main__':main()
