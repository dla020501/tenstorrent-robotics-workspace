"""Replace fixed inverse-weight reductions with direct geometry lookups."""
import ast,linecache,re,struct
from pathlib import Path
from .storage import ROOT

def install(program):
 from .mujoco_constraint_ancestry_transform_v1 import install as ancestry_install,transform as ancestry_transform
 from .mujoco_com_pos_gather_transform_v2 import transform
 from .mujoco_constraint_weight_lookup_runtime_v1 import lookup
 from .generated_runtime import freeze_static_slice_indices
 import ttnn
 original=Path(program.module.__file__).read_text();parsed=ast.parse(original)
 def table(name):
  fn=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name==name)
  call=next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Tensor')
  return ast.literal_eval(call.args[0])
 bodies=table('main_const_eval_6');weights=table('main_const_eval_22');expected=[struct.unpack('<I',struct.pack('<f',weights[int(b)*2]))[0] for b in bodies]
 kernel=(ROOT/'tt_isaac/kernels/mujoco_constraint_weight_lookup_reader_v1.cpp').read_text()
 assert [int(v.strip().rstrip('u'),16) for v in re.search(r'weights\[118\]=\{([^}]+)\}',kernel).group(1).split(',')]==expected
 # The generated index is body * 2 + 0 (const_eval_17 outputs 1 and 2).
 fn=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='main_const_eval_17')
 assigns={n.targets[0].id:n.value for n in fn.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
 ret=fn.body[-1].value.elts
 assert ret[1].id=='ttnn_full_7' and ret[2].id=='ttnn_zeros_6'
 assert next(k.value.value for k in assigns['ttnn_full_7'].keywords if k.arg=='fill_value')==2
 assert assigns['ttnn_zeros_6'].func.attr=='zeros'
 ancestry_install(program);source=ast.unparse(ancestry_transform(original)[0]);tree,counts=transform(source,[dict(target=target,source='activation_12',indices=side) for target,side in [('ttnn_add_265',0),('ttnn_add_273',1)]])
 for n in ast.walk(tree):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='static_gather':n.func.id='geometry_weight'
 source=ast.unparse(tree)+'\n';filename=program.module.__file__+'::weight_lookup_v1';linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
 program.module.geometry_weight=lookup;exec(compile(source,filename,'exec'),program.module.__dict__);program.module.static_slices_frozen=False;freeze_static_slice_indices(program.module,ttnn);return counts
