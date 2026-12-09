"""Replace remaining body-table masked reduction and recompute last-use lifetimes."""
import ast,linecache,re
from pathlib import Path
from .storage import ROOT

def install(program):
 from .mujoco_constraint_ancestry_transform_v1 import install as ancestry_install,transform as ancestry_transform
 from .mujoco_com_pos_gather_transform_v2 import transform
 from .mujoco_constraint_body_lookup_runtime_v1 import lookup
 from .generated_runtime import freeze_static_slice_indices
 import ttnn
 original=Path(program.module.__file__).read_text();tree=ast.parse(original)
 fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main_const_eval_6')
 literal=next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Tensor');table=ast.literal_eval(literal.args[0])
 kernel=(ROOT/'tt_isaac/kernels/mujoco_constraint_body_lookup_reader_v1.cpp').read_text();assert list(map(int,re.search(r'bodies\[118\]=\{([^}]+)\}',kernel).group(1).split(',')))==table
 ancestry_install(program);source=ast.unparse(ancestry_transform(original)[0]);tree,counts=transform(source,[dict(target='ttnn_reshape_15',source='activation_12',indices=[])])
 for n in ast.walk(tree):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='static_gather':n.func.id='geometry_body';n.args=n.args[:1]
 source=ast.unparse(tree)+'\n';filename=program.module.__file__+'::body_lookup_v1';linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
 program.module.geometry_body=lookup;exec(compile(source,filename,'exec'),program.module.__dict__);program.module.static_slices_frozen=False;freeze_static_slice_indices(program.module,ttnn);return counts
