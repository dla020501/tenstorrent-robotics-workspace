"""Replace closed FP32 trees with the full-FP32 SFPU sum candidate."""
import ast,copy,shutil
from pathlib import Path
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def call(node,name):
    return isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='ttnn' and node.func.attr==name


def transform(source):
    tree=ast.parse(source);body=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main');nodes=body.body;records=[];result=[];i=0
    def assignment(n):return isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
    def skip(k):
        while k<len(nodes) and isinstance(nodes[k],ast.Expr) and call(nodes[k].value,'deallocate'):k+=1
        return k
    while i<len(nodes):
        start=i;n=nodes[i]
        if not assignment(n) or not call(n.value,'slice'):result.append(n);i+=1;continue
        try:
            source_name=n.value.args[0].id;lo=ast.literal_eval(n.value.args[1]);end=ast.literal_eval(n.value.args[2]);stride=ast.literal_eval(n.value.args[3]);rows,half=end
            assert lo==[0,0] and stride==[1,1];width=half*2
            assert 32<=width<=256 and width&(width-1)==0
            # SFPU candidate covers full large Hessian reductions; physics audit required.
            assert rows>0
            current=source_name;k=i;internal=set()
            while half:
                left=nodes[k];assert assignment(left) and call(left.value,'slice')
                assert left.value.args[0].id==current and ast.literal_eval(left.value.args[1])==[0,0] and ast.literal_eval(left.value.args[2])==[rows,half] and ast.literal_eval(left.value.args[3])==[1,1]
                left_name=left.targets[0].id;k=skip(k+1);right=nodes[k];assert assignment(right) and call(right.value,'slice')
                assert right.value.args[0].id==current and ast.literal_eval(right.value.args[1])==[0,half] and ast.literal_eval(right.value.args[2])==[rows,half*2] and ast.literal_eval(right.value.args[3])==[1,1]
                right_name=right.targets[0].id;k=skip(k+1);add=nodes[k];assert assignment(add) and call(add.value,'add') and [a.id for a in add.value.args]==[left_name,right_name]
                assert any(x.arg=='dtype' and ast.unparse(x.value)=='ttnn.DataType.FLOAT32' for x in add.value.keywords)
                internal.update((left_name,right_name,add.targets[0].id));current=add.targets[0].id;k=skip(k+1);half//=2
            # Final result must survive; intermediate values must be private to tree.
            internal.remove(current)
            outside=nodes[:start]+nodes[k:]
            assert not any(isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load) and x.id in internal for block in outside for x in ast.walk(block))
            freed=[x.value.args[0].id for x in nodes[start:k] if isinstance(x,ast.Expr) and call(x.value,'deallocate')]
            assert current not in freed and source_name in freed
            result.extend(ast.parse(f'{current} = exact_reduce({source_name})\nttnn.deallocate({source_name}, False)').body)
            records.append(dict(rows=rows,width=width,input=source_name,output=current,removed_statements=k-start));i=k
        except (AssertionError,AttributeError,IndexError,TypeError,ValueError):result.append(n);i+=1
    body.body=result;tree.body.insert(0,ast.ImportFrom(module='tt_isaac.mujoco_exact_sfpu_reduce_runtime_v2',names=[ast.alias(name='exact_reduce')],level=0));return ast.unparse(ast.fix_missing_locations(tree))+'\n',records


def main():
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch-newton-exact-linear-v1'
    if folder.exists():raise FileExistsError('Preserve transformed graph experiment')
    proof=read_json(root/'exact-sfpu-reduce-v2/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
    folder.mkdir();sources={**proof['sources_sha256'],str(root/'exact-sfpu-reduce-v2/native.json'):digest(root/'exact-sfpu-reduce-v2/native.json'),str(Path(__file__)):digest(__file__)};records={};outputs={}
    for name in ('linear','search'):
        old=root/('batch-newton-v1' if name=='linear' else 'batch-newton-sfpu-search-v1')/name/'codegen/graph_0';new=folder/name/'codegen/graph_0'
        for p in old.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:sources[str(p)]=digest(p)
        shutil.copytree(old,new,ignore=shutil.ignore_patterns('__pycache__'))
        code,records[name]=transform((old/'main.py').read_text()) if name=='linear' else ((old/'main.py').read_text(),[]);assert name=='search' or records[name];(new/'main.py').write_text(code)
        for p in new.rglob('*'):
            if p.is_file():outputs[str(p)]=digest(p)
    write_json(folder/'export.json',dict(passed=True,sources_sha256=sources,outputs_sha256=outputs,replacements=records,checked_at=now(),native_verified=False));print({k:len(v) for k,v in records.items()})


if __name__=='__main__':main()
