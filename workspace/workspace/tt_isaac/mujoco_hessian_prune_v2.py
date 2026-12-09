"""Drop the unused gradient branch from a verified straight-line assembly graph."""
import ast,linecache
from pathlib import Path

def matrix_function(source):
 tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main')
 assert isinstance(fn.body[-1],ast.Return) and isinstance(fn.body[-1].value,ast.List) and len(fn.body[-1].value.elts)==2
 result=fn.body[-1].value.elts[0];assert isinstance(result,ast.Name)
 needed={result.id};kept=set();defined=set();before=0
 for i,node in reversed(list(enumerate(fn.body[:-1]))):
  if isinstance(node,ast.Assign):
   assert len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
   name=node.targets[0].id;before+=1
   if name in needed:
    kept.add(i);defined.add(name);needed.remove(name)
    needed.update(n.id for n in ast.walk(node.value) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load))
  elif isinstance(node,ast.Global):kept.add(i)
  else:
   assert isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='deallocate'
 for i,node in enumerate(fn.body[:-1]):
  if isinstance(node,ast.Expr):
   arg=node.value.args[0];assert isinstance(arg,ast.Name)
   if arg.id in defined:kept.add(i)
 fn.body=[node for i,node in enumerate(fn.body[:-1]) if i in kept]+[ast.Return(value=ast.List(elts=[result],ctx=ast.Load()))]
 tree=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
 return tree,{'assignments_before':before,'assignments_after':len(defined)}

def install(program):
 tree,counts=matrix_function(Path(program.module.__file__).read_text())
 source=ast.unparse(tree)+'\n';filename=program.module.__file__+'::hessian_only_v2'
 linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
 exec(compile(source,filename,'exec'),program.module.__dict__)
 # Reapply static metadata freezing lost when rebuilding the original source AST.
 # This runs during initialization, before the physics readback guard begins.
 import ttnn
 from .generated_runtime import freeze_static_slice_indices
 program.module.static_slices_frozen=False
 freeze_static_slice_indices(program.module,ttnn)
 return counts
