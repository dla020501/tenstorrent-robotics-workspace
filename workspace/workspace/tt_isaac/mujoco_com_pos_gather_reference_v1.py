"""Prove static one-hot gather patterns in the existing COM-position graph."""
import ast,types
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .mujoco_g29_status import closed
from .decplm_parameter_world import digest
class Ops:
 add=staticmethod(np.add);multiply=staticmethod(np.multiply);eq=staticmethod(np.equal);ne=staticmethod(np.not_equal);gt=staticmethod(np.greater);logical_and=staticmethod(np.logical_and);where=staticmethod(np.where);minimum=staticmethod(np.minimum);reshape=staticmethod(np.reshape)
 @staticmethod
 def relu(x):return np.maximum(x,0)
 @staticmethod
 def constant(shape,dtype,data):return np.array(data,dtype=dtype).reshape(shape)
 @staticmethod
 def full(shape,fill_value,dtype):return np.full(shape,fill_value,dtype=dtype)
 @staticmethod
 def zeros(shape,dtype):return np.zeros(shape,dtype=dtype)
 @staticmethod
 def arange(start,end,step,**kw):return np.arange(start,end,step,dtype=kw['dtype']).reshape(kw['shape'])
def analyze(source):
 tree=ast.parse(source);outer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cpu_hoisted_const_eval_68c38eac');inner=outer.body[0];assert isinstance(inner,ast.FunctionDef)
 assert all(isinstance(n,(ast.Assign,ast.Return)) for n in inner.body)
 for n in ast.walk(inner):
  if isinstance(n,ast.Call):assert isinstance(n.func,ast.Attribute) and n.func.value.id=='ttir_cpu' and hasattr(Ops,n.func.attr)
 scope={'__builtins__':{},'ttir_cpu':Ops,'torch':types.SimpleNamespace(int32=np.int32)};exec(compile(ast.Module(body=[inner],type_ignores=[]),'<static-com-masks>','exec'),scope);masks=scope[inner.name]()
 fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main');defs={n.targets[0].id:n.value for n in fn.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
 def resolve(v):return defs[v.id] if isinstance(v,ast.Name) else v
 def is_call(v,name):return isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and v.func.attr==name
 def mask_index(v):
  v=resolve(v)
  if isinstance(v,ast.Subscript) and isinstance(v.value,ast.Name) and v.value.id=='var_7':return ast.literal_eval(v.slice)
  return None
 records=[]
 for target,value in defs.items():
  if not (isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='exact_reduce'):continue
  pad=resolve(value.args[0])
  if not is_call(pad,'pad'):continue
  reshape=resolve(pad.args[0])
  if not is_call(reshape,'reshape'):continue
  permute=resolve(reshape.args[0])
  if not is_call(permute,'permute') or ast.literal_eval(permute.args[1])!=[0,2,1]:continue
  where=resolve(permute.args[0])
  if not is_call(where,'where'):continue
  index=mask_index(where.args[0])
  if index is None or not isinstance(where.args[2],ast.Name) or where.args[2].id!='var_18':continue
  mask=masks[index];assert mask.ndim==3 and mask.shape[1:]==(54,1) and np.all(np.sum(mask,axis=1)==1)
  indices=np.argmax(mask[:,:,0],axis=1);shape=ast.literal_eval(reshape.args[1]);assert shape[1]==54 and shape[0]%len(indices)==0
  records.append(dict(target=target,source=ast.unparse(where.args[1]),mask_index=index,indices=indices.tolist(),width=shape[0]//len(indices),rows=shape[0],selected_values=len(indices),dense_mask_elements=int(mask.size)))
 return records

def main():
 root=DATA/'decplm';folder=root/'mujoco-adaptive/com-pos-gather-map-v1';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError(path)
 p=root/'mujoco-adaptive/batch16-shared-dot-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources={**proof['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 graph=root/'parameterized-core/batch16-opt-v2/com_pos/codegen/graph_0/main.py';sources[str(graph)]=digest(graph);records=analyze(graph.read_text());assert records
 write_json(path,dict(passed=True,sources_sha256=sources,records=records,replaceable_reductions=len(records),scope='Static mapping only. Native gather semantics, signed-zero/subnormal behavior, stage parity and performance still require validation. No runtime physics CPU readback.',checked_at=now()));print('COM_GATHER_MAP',len(records),[(r['target'],len(r['indices']),r['width']) for r in records])
if __name__=='__main__':main()
