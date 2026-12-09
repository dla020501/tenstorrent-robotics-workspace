"""Replace two one-hot root COM reductions, pruning only dead dependencies."""
import ast,linecache
from pathlib import Path

def transform(source):
 tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main');replaced=[]
 for n in fn.body:
  if isinstance(n,ast.Assign) and n.targets[0].id in ('ttnn_reshape_71','ttnn_reshape_134','ttnn_reshape_81','ttnn_reshape_139'):
   name=n.targets[0].id;side=0 if name in ('ttnn_reshape_71','ttnn_reshape_81') else 1;expr=f'root_com(activation_2,activation_12,{side})' if name in ('ttnn_reshape_71','ttnn_reshape_134') else f'ancestry(activation_12,{side})';n.value=ast.parse(expr,mode='eval').body;replaced.append(name)
 assert len(replaced)==4
 needed={n.id for n in ast.walk(fn.body[-1]) if isinstance(n,ast.Name)};kept=set();defined=set();before=0
 for i,n in reversed(list(enumerate(fn.body[:-1]))):
  if isinstance(n,ast.Assign):
   assert len(n.targets)==1 and isinstance(n.targets[0],ast.Name);name=n.targets[0].id;before+=1
   if name in needed:kept.add(i);defined.add(name);needed.remove(name);needed.update(x.id for x in ast.walk(n.value) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load))
  elif isinstance(n,ast.Global):kept.add(i)
  else:assert isinstance(n,ast.Expr) and n.value.func.attr=='deallocate'
 for i,n in enumerate(fn.body[:-1]):
  if isinstance(n,ast.Expr) and n.value.args[0].id in defined-{'activation_2','activation_12'}:kept.add(i)
 fn.body=[n for i,n in enumerate(fn.body[:-1]) if i in kept]+[fn.body[-1]]
 return ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),dict(assignments_before=before,assignments_after=len(defined),replaced=replaced)

def install(program):
 from .mujoco_constraint_root_com_runtime_v1 import root_com
 from .mujoco_constraint_ancestry_runtime_v1 import ancestry
 from .generated_runtime import freeze_static_slice_indices
 import ttnn
 tree,counts=transform(Path(program.module.__file__).read_text());source=ast.unparse(tree)+'\n';filename=program.module.__file__+'::ancestry_v1';linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename);program.module.root_com=root_com;program.module.ancestry=ancestry;exec(compile(source,filename,'exec'),program.module.__dict__);program.module.static_slices_frozen=False;freeze_static_slice_indices(program.module,ttnn);return counts
