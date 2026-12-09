"""Remove the discarded inverse acceleration, retaining the original force DAG."""
import ast,copy,shutil
from pathlib import Path
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def prune(source,output_index=0):
    tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main');ret=fn.body[-1]
    assert isinstance(ret,ast.Return) and isinstance(ret.value,ast.List)
    output=ret.value.elts[output_index];assert isinstance(output,ast.Name)
    needed={output.id};kept=[];before=len(fn.body)
    for n in reversed(fn.body[:-1]):
        if isinstance(n,ast.Assign):
            assert len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
            if n.targets[0].id in needed:
                kept.append(n);needed.update(x.id for x in ast.walk(n.value) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load))
        elif isinstance(n,ast.Global):kept.append(n)
        else:assert isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='ttnn.deallocate'
    keep_ids={id(n) for n in kept};live={n.targets[0].id for n in kept if isinstance(n,ast.Assign)}
    body=[]
    for n in fn.body[:-1]:
        if id(n) in keep_ids:body.append(n)
        elif isinstance(n,ast.Expr) and isinstance(n.value.args[0],ast.Name) and n.value.args[0].id in live:body.append(n)
    ret.value.elts=[output];body.append(ret);fn.body=body
    selected=sorted({ast.literal_eval(n.slice) for n in ast.walk(fn) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=='activations'})
    for n in ast.walk(fn):
        if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=='activations':n.slice=ast.Constant(selected.index(ast.literal_eval(n.slice)))
    return ast.unparse(ast.fix_missing_locations(tree))+'\n',selected,dict(before_statements=before,after_statements=len(body),output=output.id)


def main():
    base=DATA/'decplm';old=base/'parameterized-core/batch4';folder=base/'mujoco-adaptive/batch-force-only-v1'
    if folder.exists():raise FileExistsError('Preserve force-only graph experiment')
    contract=read_json(old/'contract.json');info=next(s for s in contract['stages'] if s['name']=='fwd_acceleration');graph=old/'fwd_acceleration/codegen/graph_0';assert digest(graph/'main.py')==info['graph_sha256']
    names=read_json(base/'runtime/schema.json')['names'];assert info['output_leaves']==[names['qfrc_smooth'],names['qacc_smooth']]
    code,selected,stats=prune((graph/'main.py').read_text());target=folder/'codegen/graph_0';shutil.copytree(graph,target,ignore=shutil.ignore_patterns('__pycache__'));(target/'main.py').write_text(code)
    new=copy.deepcopy(contract);stage=next(s for s in new['stages'] if s['name']=='fwd_acceleration')
    for key in ('inputs','input_shapes','source_input_selection'):stage[key]=[stage[key][i] for i in selected]
    for key in ('output_leaves','output_shapes'):stage[key]=stage[key][:1]
    stage['graph_sha256']=digest(target/'main.py');stage['operations']=None
    write_json(folder/'contract.json',new)
    sources={str(p):digest(p) for p in (Path(__file__),old/'contract.json',base/'runtime/schema.json')}
    for p in graph.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:sources[str(p)]=digest(p)
    outputs={str(p):digest(p) for p in target.rglob('*') if p.is_file()};outputs[str(folder/'contract.json')]=digest(folder/'contract.json')
    write_json(folder/'export.json',dict(passed=True,sources_sha256=sources,outputs_sha256=outputs,input_selection=selected,statistics=stats,physics_verified=False,checked_at=now()));print('FORCE_ONLY_GRAPH',selected,stats)


if __name__=='__main__':main()
