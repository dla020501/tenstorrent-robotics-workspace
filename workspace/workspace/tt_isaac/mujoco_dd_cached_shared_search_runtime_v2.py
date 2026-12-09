"""Reusable device-only DD candidate search with audited FP64 finish."""
from .mujoco_dd_cached_finish_runtime_v1 import Finish
from .mujoco_dd_raw_matvec_runtime import Probe
from .mujoco_dd_difference_matvec_runtime import Probe as Difference
from .mujoco_dd_dot_runtime_v2 import Probe as Dot
from .mujoco_dd_gather_change_half_runtime_v2 import Probe as Gather
from .mujoco_dd_reduce_runtime import Probe as Reduce
from .mujoco_dd_gather_limit_runtime import Probe as Limit
from .mujoco_dd_gather_objective_runtime import Probe as Objective
from .mujoco_dd_candidate_select_runtime import Select
from .mujoco_dd_direction_tiles_runtime_v1 import Convert
import numpy as np
class DeviceDDSearch(Finish):
 def __init__(self,device,batch_size,metadata):
  import torch,ttnn as tt
  assert batch_size==16 and metadata[3]==50
  super().__init__(device,batch_size,metadata)
  def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
  self.raw_direction=tt.from_torch(torch.zeros((16,128),dtype=torch.uint32),dtype=tt.uint32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
  self.direction_tiles=Convert(device,self.raw_direction)
  def zeros(rows):return tt.from_torch(torch.zeros((rows,64)),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
  matrices=[[zeros(rows),zeros(rows)] for rows in (3648,864)];products=[Probe(device,[*matrix,self.raw_direction]) for matrix in matrices]
  vectors=[upload(np.zeros((16,64),np.float32)) for _ in range(3)];differences=[Difference(device,[*matrices[0],vectors[0],vectors[2]]),Difference(device,[*matrices[1],vectors[0],vectors[1]])]
  mass_vectors=[[zeros(32),zeros(32)] for _ in range(2)];terms=[Dot(device,[*matrix,*self.direction_tiles.outputs]) for matrix in mass_vectors]
  gather_inputs=[upload(np.zeros((16,256),np.float32)) for _ in range(6)]+[upload(np.zeros((16,1024),np.float32))];gather=Gather(device,gather_inputs,metadata[0]);reduce_inputs=[tt.empty((832,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)];contact_reduce=Reduce(device,reduce_inputs)
  limit_gather=Limit(device,gather_inputs[:6]);limit_inputs=[tt.empty((832,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)];limit_reduce=Reduce(device,limit_inputs);objective=Objective(device,[*contact_reduce.outputs,*limit_reduce.outputs,*terms[0].outputs,*terms[1].outputs]);selector=Select(device,objective.outputs)
  self.matrices=matrices
  self.products=products
  self.vectors=vectors
  self.differences=differences
  self.mass_vectors=mass_vectors
  self.terms=terms
  self.gather_inputs=gather_inputs
  self.gather=gather
  self.reduce_inputs=reduce_inputs
  self.contact_reduce=contact_reduce
  self.limit_gather=limit_gather
  self.limit_inputs=limit_inputs
  self.limit_reduce=limit_reduce
  self.objective=objective
  self.selector=selector
 def prepare_inputs(self,values,free):
  tt=self.tt;slots=[*values,free]
  for index,matrix in zip((4,1),self.matrices):
   padded=tt.pad(slots[index],[(0,0),(0,0),(0,10)],0.);value=tt.to_layout(tt.reshape(padded,(matrix[0].shape[0],64)),tt.TILE_LAYOUT);tt.copy(value,matrix[0])
  tt.copy(tt.pad(free,[(0,0),(0,10)],0.),self.vectors[1])
  for index,dst in zip((6,5),self.gather_inputs[4:6]):tt.copy(tt.pad(slots[index],[(0,0),(0,28)],0.),dst)
  tt.copy(tt.reshape(tt.pad(slots[3],[(0,0),(0,0),(0,11)],0.),(16,1024)),self.gather_inputs[6])
  self.prepare_finish_inputs(values,free)
  self.prepared_addresses=tuple(v.buffer_address() for v in slots)
 def __call__(self,values,free,direction):
  tt=self.tt;slots=[*values,free];tt.copy(direction,self.raw_direction);self.direction_tiles()
  assert self.prepared_addresses==tuple(v.buffer_address() for v in slots)
  matrices=self.matrices
  products=self.products
  vectors=self.vectors
  differences=self.differences
  mass_vectors=self.mass_vectors
  terms=self.terms
  gather_inputs=self.gather_inputs
  gather=self.gather
  reduce_inputs=self.reduce_inputs
  contact_reduce=self.contact_reduce
  limit_gather=self.limit_gather
  limit_inputs=self.limit_inputs
  limit_reduce=self.limit_reduce
  objective=self.objective
  selector=self.selector
  for product in products:product(0)
  for index,dst in zip((0,),vectors[:1]):tt.copy(tt.pad(slots[index],[(0,0),(0,10)],0.),dst)
  for product in differences:product(0)
  for product,matrix,term in zip((differences[1],products[1]),mass_vectors,terms):
   for src,dst in zip(product.outputs,matrix):
    value=tt.reshape(tt.to_layout(src,tt.ROW_MAJOR_LAYOUT),(16,54));value=tt.pad(value,[(0,16),(0,10)],0.);tt.copy(tt.to_layout(value,tt.TILE_LAYOUT),dst)
   term(0)
  for product,destinations in zip((differences[0],products[0]),(gather_inputs[:2],gather_inputs[2:4])):
   for src,dst in zip(product.outputs,destinations):tt.copy(tt.pad(tt.reshape(tt.to_layout(src,tt.ROW_MAJOR_LAYOUT),(16,228)),[(0,0),(0,28)],0.),dst)
  gather(0)
  for src,dst in zip(gather.outputs,reduce_inputs):tt.copy(tt.reshape(src,(832,64)),dst)
  contact_reduce(0);limit_gather(0)
  for src,dst in zip(limit_gather.outputs,limit_inputs):tt.copy(tt.reshape(src,(832,64)),dst)
  limit_reduce(0);objective(0);selector()
  return super().__call__(values,free,direction,selector.output)
