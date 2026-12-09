"""Fuse only the two closed full-Hessian outer-product reduction chains."""
import ast,shutil
from pathlib import Path
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def transform(source):
    tree=ast.parse(source);body=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main');nodes=body.body
    assignments={n.targets[0].id:(i,n.value) for i,n in enumerate(nodes) if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)};changes=[]
    def func(v,name):return isinstance(v,ast.Call) and ast.unparse(v.func)==name
    for target,(end,call) in assignments.items():
        if not func(call,'exact_reduce'):continue
        padname=call.args[0].id;pi,pad=assignments[padname]
        assert func(pad,'ttnn.pad')
        reshname=pad.args[0].id;ri,reshape=assignments[reshname]
        shape=ast.literal_eval(reshape.args[1])
        if shape not in ([11664,228],[11664,192]):continue
        k=shape[1];assert func(reshape,'ttnn.reshape') and ast.literal_eval(pad.args[1])==[[0,0],[0,256-k]] and ast.literal_eval(pad.args[2])==0.
        prodname=reshape.args[0].id;start,prod=assignments[prodname];assert func(prod,'ttnn.multiply') and len(prod.args)==2 and any(x.arg=='dtype' and ast.unparse(x.value)=='ttnn.DataType.FLOAT32' for x in prod.keywords)
        assert start<ri<pi<end
        private={prodname,reshname,padname};outside=nodes[:start]+nodes[end+1:]
        # The pad is normally released immediately after the reduction.
        assert func(nodes[end+1].value,'ttnn.deallocate') and nodes[end+1].value.args[0].id==padname
        outside=nodes[:start]+nodes[end+2:]
        assert not any(isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load) and x.id in private for n in outside for x in ast.walk(n))
        preserved=[]
        for n in nodes[start:end+2]:
            if isinstance(n,ast.Assign):assert n.targets[0].id in private|{target}
            else:
                assert isinstance(n,ast.Expr) and func(n.value,'ttnn.deallocate')
                if n.value.args[0].id not in private:preserved.append(n)
        a,b=map(ast.unparse,prod.args)
        replacement=ast.parse(f'{target} = outer_dot(ttnn.reshape({a}, (4,54,{k})), ttnn.reshape({b}, (4,54,{k})))').body+preserved
        changes.append((start,end+2,replacement,dict(rows=11664,width=k,input_left=a,input_right=b,output=target)))
    assert len(changes)==2 and {x[3]['width'] for x in changes}=={192,228}
    for start,end,replacement,_ in reversed(changes):nodes[start:end]=replacement
    tree.body.insert(0,ast.ImportFrom(module='tt_isaac.mujoco_outer_dot_runtime_v2',names=[ast.alias(name='outer_dot')],level=0))
    return ast.unparse(ast.fix_missing_locations(tree))+'\n',[x[3] for x in changes]


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch-newton-outer-dot-v1'
    if folder.exists():raise FileExistsError('Preserve graph experiment')
    p=root/'outer-dot-v2/audit.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256'])
    old=root/'batch-newton-exact-linear-v1/linear/codegen/graph_0';new=folder/'linear/codegen/graph_0';sources={**a['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
    for p in old.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:sources[str(p)]=digest(p)
    code,records=transform((old/'main.py').read_text());shutil.copytree(old,new,ignore=shutil.ignore_patterns('__pycache__'));(new/'main.py').write_text(code)
    write_json(folder/'export.json',dict(passed=True,sources_sha256=sources,outputs_sha256={str(p):digest(p) for p in new.rglob('*') if p.is_file()},replacements=records,checked_at=now(),physics_verified=False));print('OUTER_DOT_EXPORT',records)

if __name__=='__main__':main()
