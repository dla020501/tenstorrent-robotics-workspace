"""Prove static body selections in velocity, including constant upload ordering."""
import ast, types
from pathlib import Path
import numpy as np
from .mujoco_com_pos_gather_reference_v1 import Ops as BaseOps
from .storage import DATA,read_json,write_json,now
from .mujoco_g29_status import closed
from .decplm_parameter_world import digest
class Ops(BaseOps):
 ones=staticmethod(np.ones);ge=staticmethod(np.greater_equal);broadcast=staticmethod(np.broadcast_to)
def analyze(source):
 tree=ast.parse(source)
 def function(name):return next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 inner=function('cpu_hoisted_const_eval_a786e77d').body[0]
 assert isinstance(inner,ast.FunctionDef) and all(isinstance(n,(ast.Assign,ast.Return)) for n in inner.body)
 for n in ast.walk(inner):
  if isinstance(n,ast.Call):assert isinstance(n.func,ast.Attribute) and n.func.value.id=='ttir_cpu' and hasattr(Ops,n.func.attr)
 scope={'__builtins__':{},'ttir_cpu':Ops,'torch':types.SimpleNamespace(int32=np.int32)}
 exec(compile(ast.Module(body=[inner],type_ignores=[]),'<velocity-static-masks>','exec'),scope)
 masks=scope[inner.name]()
 upload=function('main_const_eval_5')
 defs={n.targets[0].id:n.value for n in upload.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
 def original(v):
  while v.id in defs:
   v=defs[v.id];assert isinstance(v,ast.Call) and v.func.attr in ('to_layout','to_device');v=v.args[0]
  assert v.id.startswith('v_');return int(v.id[2:])
 order=[original(v) for v in upload.body[-1].value.elts];assert sorted(order)==list(range(len(masks)))
 defs={n.targets[0].id:n.value for n in function('_main').body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
 def resolve(v):return defs[v.id] if isinstance(v,ast.Name) else v
 def call(v,name):return isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and v.func.attr==name
 records=[]
 for target,value in defs.items():
  if not (isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='exact_reduce'):continue
  pad=resolve(value.args[0])
  if not call(pad,'pad'):continue
  reshape=resolve(pad.args[0])
  if not call(reshape,'reshape'):continue
  permute=resolve(reshape.args[0])
  if not call(permute,'permute') or ast.literal_eval(permute.args[1]) not in ([0,2,1],[0,1,3,2]):continue
  where=resolve(permute.args[0])
  if not call(where,'where') or ast.unparse(where.args[2]) not in ('var_23','var_24'):continue
  index=resolve(where.args[0])
  if not (isinstance(index,ast.Subscript) and ast.unparse(index.value)=='var_1'):continue
  index=order[ast.literal_eval(index.slice)];mask=masks[index]
  if mask.shape[-2:]!=(54,1):continue
  mask=mask.reshape(-1,54);assert np.all(mask.sum(axis=1)==1)
  shape=ast.literal_eval(reshape.args[1]);assert shape[1]==54 and shape[0]%len(mask)==0
  source_expr=resolve(where.args[1])
  if not call(source_expr,'reshape'):continue
  source_shape=ast.literal_eval(source_expr.args[1]);assert all(x==1 for x in source_shape[:-2]) and source_shape[-2:]==[54,shape[0]//len(mask)]
  records.append(dict(target=target,source=ast.unparse(where.args[1]),mask_index=index,indices=np.argmax(mask,axis=1).tolist(),width=shape[0]//len(mask),rows=shape[0],source_shape=source_shape))
 return records,order

def main():
 root=DATA/'decplm';folder=root/'mujoco-adaptive/velocity-gather-map-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError(path)
 p=root/'mujoco-adaptive/batch16-com-gather-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources={**proof['sources_sha256'],str(p):digest(p)}
 graph=root/'parameterized-core/batch16-opt-v2/fwd_velocity/codegen/graph_0/main.py'
 for p in (Path(__file__),Path(__file__).with_name('mujoco_com_pos_gather_reference_v1.py'),graph):sources[str(p)]=digest(p)
 records,order=analyze(graph.read_text());assert records
 write_json(path,dict(passed=True,sources_sha256=sources,records=records,upload_order=order,scope='Static proof only; requires native and full-stage parity before integration.',checked_at=now()))
 print('VELOCITY_GATHER_MAP',len(records),[(r['target'],len(r['indices']),r['width']) for r in records])
if __name__=='__main__':main()
