"""Replace proven static selections and recompute retained tensor lifetimes."""
import ast,linecache
from pathlib import Path
from .storage import DATA,read_json
from .mujoco_g29_status import closed

def transform(source,records):
 tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main');mapping={r['target']:r for r in records};replaced=[];dealloc={}
 for n in fn.body:
  if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in mapping:
   r=mapping[n.targets[0].id];n.value=ast.parse(f"static_gather({r['source']},{r['indices']!r})",mode='eval').body;replaced.append(r['target'])
  elif isinstance(n,ast.Expr):
   assert isinstance(n.value,ast.Call) and n.value.func.attr=='deallocate';dealloc[n.value.args[0].id]=n
 assert set(replaced)==set(mapping)
 needed={n.id for n in ast.walk(fn.body[-1]) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)};kept=[];before=0
 for n in reversed(fn.body[:-1]):
  if isinstance(n,ast.Assign):
   before+=1;assert len(n.targets)==1 and isinstance(n.targets[0],ast.Name);name=n.targets[0].id
   if name in needed:kept.append(n);needed.remove(name);needed.update(x.id for x in ast.walk(n.value) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load))
  elif isinstance(n,ast.Global):kept.append(n)
  else:assert isinstance(n,ast.Expr)
 kept=kept[::-1]+[fn.body[-1]];last={}
 for i,n in enumerate(kept):
  for x in ast.walk(n):
   if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load) and x.id in dealloc:last[x.id]=i
 body=[]
 for i,n in enumerate(kept):
  body.append(n)
  if i<len(kept)-1:body.extend(dealloc[name] for name,pos in last.items() if pos==i)
 fn.body=body
 return ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),dict(assignments_before=before,assignments_after=sum(isinstance(n,ast.Assign) for n in kept),replaced=replaced)

def install(program):
 from .mujoco_static_gather_runtime_v5 import gather
 from .generated_runtime import freeze_static_slice_indices
 import ttnn
 root=DATA/'decplm/mujoco-adaptive'
 for path in (root/'velocity-gather-map-v1/reference.json',root/'static-gather-v4/native.json'):
  proof=read_json(path);assert proof['passed'] and closed(proof['sources_sha256'])
 records=read_json(root/'velocity-gather-map-v1/reference.json')['records'];tree,counts=transform(Path(program.module.__file__).read_text(),records)
 source=ast.unparse(tree)+'\n';filename=program.module.__file__+'::velocity_gather_v1';linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
 program.module.static_gather=gather;exec(compile(source,filename,'exec'),program.module.__dict__);program.module.static_slices_frozen=False;freeze_static_slice_indices(program.module,ttnn);return counts
