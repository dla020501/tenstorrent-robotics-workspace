"""Co-schedule independent original provider kernels on disjoint device cores."""
import ast,inspect,textwrap
from .mujoco_collision_raw_runtime_v1 import RawProvider

class ScheduledProvider:
 def __init__(self,provider,flags,group):
  self.group_flags,self.group_index=flags,group
  self.provider=provider.provider if isinstance(provider,RawProvider) else provider
  original=type(self.provider).__call__;tree=ast.parse(textwrap.dedent(inspect.getsource(original)));fn=tree.body[0]
  assert isinstance(fn.body[-1],ast.Return) and isinstance(fn.body[-2],ast.Assign) and fn.body[-2].targets[0].id=='values'
  fn.body=fn.body[:-2]+[ast.Return(ast.Constant(None))];found=[0,0,0]
  for node in ast.walk(fn):
   if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
    if node.targets[0].id=='n':node.value=ast.parse('self.lanes',mode='eval').body;found[0]+=1
    if node.targets[0].id=='coords':node.value=ast.parse('[tt.CoreCoord((i+self.offset)%grid.x,(i+self.offset)//grid.x) for i in range(n)]',mode='eval').body;found[1]+=1
   if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='tt' and node.func.attr=='generic_op':
    node.func=ast.parse('self.collect',mode='eval').body;found[2]+=1
  assert found==[1,1,1],found
  found=[0,0,0]
  for node in ast.walk(fn):
   if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='tensors':
    node.value=ast.BinOp(node.value,ast.Add(),ast.parse('[self.group_flags]',mode='eval').body);found[0]+=1
   if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Subscript) and isinstance(node.targets[0].value,ast.Subscript) and isinstance(node.targets[0].value.value,ast.Name) and node.targets[0].value.value.id=='args':
    node.value=ast.BinOp(node.value,ast.Add(),ast.parse('[self.group_index]',mode='eval').body);found[1]+=1
   if isinstance(node,ast.keyword) and node.arg=='cbs':
    assert isinstance(node.value,ast.List) and len(node.value.elts)==1
    node.value.elts.append(ast.parse('tt.CBDescriptor(total_size=4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=31,data_format=tt.uint32,page_size=4096)])',mode='eval').body);found[2]+=1
  assert found==[1,1,1],found
  scope=dict(original.__globals__);scope['KERNELS']={k:v.replace('.cpp','_masked_v1.cpp') for k,v in scope['KERNELS'].items()}
  exec(compile(ast.fix_missing_locations(tree),inspect.getfile(original)+'::scheduled','exec'),scope);self.run=scope[fn.name]
 def __getattr__(self,name):return getattr(self.provider,name)
 def collect(self,tensors,program):self.result=(tensors,program)
 def __call__(self,args,offset,lanes):
  self.offset,self.lanes=offset,lanes;self.run(self,*args);return self.result

class Scheduler:
 def __init__(self,collision):
  self.cache={};self.collision=collision;self.providers={name:ScheduledProvider(p,collision.broadphase.raw_groups,next(i for i,g in enumerate(collision.groups) if g['id']==name)) for name,p in collision.providers.items()}
 def run(self,active,args):
  c=self.collision;tt=c.tt;grid=c.device.compute_with_storage_grid_size();budget=min(120,grid.x*grid.y)
  active=[i for i,g in enumerate(c.groups) if g['id'] in self.providers]
  cacheable=all(v.layout==tt.ROW_MAJOR_LAYOUT for v in args)
  key=(tuple(active),tuple(v.buffer_address() for v in args))
  if cacheable and key in self.cache:
   tensors,program=self.cache[key];tt.generic_op(tensors,program);return
  names=[c.groups[i]['id'] for i in active];assert len(names)<=budget
  if not names:return
  tasks=[self.providers[name].pairs*c.b for name in names];lanes=[1]*len(names)
  for _ in range(budget-len(names)):
   candidates=[i for i in range(len(names)) if lanes[i]<tasks[i]]
   if not candidates:break
   i=max(candidates,key=lambda i:tasks[i]/lanes[i]);lanes[i]+=1
  tensors=[];kernels=[];cbs=[];offset=0
  for name,n in zip(names,lanes):
   ts,program=self.providers[name](args,offset,n);offset+=n
   tensors.extend(ts);kernels.extend(program.kernels);cbs.extend(program.cbs)
  program=tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[])
  if cacheable:self.cache[key]=(tensors,program)
  tt.generic_op(tensors,program)
