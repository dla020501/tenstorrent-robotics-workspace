"""Device group flags skip only environments ignored by collision assembly."""
import ast,inspect,textwrap
from .mujoco_collision_raw_runtime_v1 import RawProvider
class PairMaskedProvider:
 def __init__(self,provider,flags,start):
  self.provider=provider.provider if isinstance(provider,RawProvider) else provider
  self.pair_flags,self.pair_start=flags,start
  original=type(self.provider).__call__;tree=ast.parse(textwrap.dedent(inspect.getsource(original)));fn=tree.body[0]
  assert isinstance(fn.body[-1],ast.Return) and isinstance(fn.body[-2],ast.Assign) and fn.body[-2].targets[0].id=='values'
  fn.body=fn.body[:-2]+[ast.Return(ast.Constant(None))]
  found=[0,0,0]
  for node in ast.walk(fn):
   if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='tensors':
    node.value=ast.BinOp(node.value,ast.Add(),ast.parse('[self.pair_flags]',mode='eval').body);found[0]+=1
   if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Subscript) and isinstance(node.targets[0].value,ast.Subscript) and isinstance(node.targets[0].value.value,ast.Name) and node.targets[0].value.value.id=='args':
    node.value=ast.BinOp(node.value,ast.Add(),ast.parse('[self.pair_start,self.slots,*self.widths]',mode='eval').body);found[1]+=1
   if isinstance(node,ast.keyword) and node.arg=='cbs':
    assert isinstance(node.value,ast.List) and len(node.value.elts)==1
    node.value.elts.append(ast.parse('tt.CBDescriptor(total_size=4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=31,data_format=tt.uint32,page_size=4096)])',mode='eval').body);found[2]+=1
  assert found==[1,1,1],found
  scope=dict(original.__globals__);scope['KERNELS']={k:v.replace('.cpp','_pair_masked_v2.cpp') for k,v in scope['KERNELS'].items()}
  exec(compile(ast.fix_missing_locations(tree),inspect.getfile(original)+'::pair_mask_v1','exec'),scope);self.run=scope[fn.name]
 def __getattr__(self,name):return getattr(self.provider,name)
 def __call__(self,*inputs):return self.run(self,*inputs)
def install(collision):
 import numpy as np
 from .storage import DATA,read_json
 from .mujoco_g29_status import closed
 from .decplm_parameter_world import digest
 folder=DATA/'decplm/mujoco-adaptive/collision-pair-map-v2';proof=read_json(folder/'reference.json')
 assert proof['passed'] and closed(proof['sources_sha256']) and digest(folder/'mapping.npz')==proof['outputs_sha256']['mapping.npz']
 with np.load(folder/'mapping.npz') as z:
  starts={}
  for name,p in collision.providers.items():
   indices=z[name];assert len(indices)==p.pairs and np.array_equal(indices,indices[0]+np.arange(p.pairs));starts[name]=int(indices[0])
 collision.providers={name:PairMaskedProvider(p,collision.broadphase.raw_pairs,starts[name]) for name,p in collision.providers.items()}
 return len(collision.providers)
