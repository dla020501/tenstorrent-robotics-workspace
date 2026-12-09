"""Diagnostic stage boundaries only; same DD operations and FP64 finish."""
from .mujoco_dd_search_runtime import DeviceDDSearch
from .mujoco_dd_selected_finish_runtime import Finish
class ProfileSearch(DeviceDDSearch):
 def matrix_prepare_direction_products(self,values,free,direction):
  tt=self.tt;slots=[*values,free]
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
  tt.copy(direction,self.raw_direction)
  for index,matrix,product in zip((4,1),matrices,products):
   padded=tt.pad(slots[index],[(0,0),(0,0),(0,10)],0.);value=tt.to_layout(tt.reshape(padded,(matrix[0].shape[0],64)),tt.TILE_LAYOUT);tt.copy(value,matrix[0]);product(0)
 def acceleration_products(self,values,free,direction):
  tt=self.tt;slots=[*values,free]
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
  for index,dst in zip((0,7),vectors[:2]):tt.copy(tt.pad(slots[index],[(0,0),(0,10)],0.),dst)
  for product in differences:product(0)
 def mass_coefficients(self,values,free,direction):
  tt=self.tt;slots=[*values,free]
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
  for product,matrix,term in zip((differences[1],products[1]),mass_vectors,terms):
   for src,dst in zip(product.outputs,matrix):
    value=tt.reshape(tt.to_layout(src,tt.ROW_MAJOR_LAYOUT),(16,54));value=tt.pad(value,[(0,16),(0,10)],0.);tt.copy(tt.to_layout(value,tt.TILE_LAYOUT),dst)
   term(0)
 def contact_prepare_and_cost(self,values,free,direction):
  tt=self.tt;slots=[*values,free]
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
  for product,destinations in zip((differences[0],products[0]),(gather_inputs[:2],gather_inputs[2:4])):
   for src,dst in zip(product.outputs,destinations):tt.copy(tt.pad(tt.reshape(tt.to_layout(src,tt.ROW_MAJOR_LAYOUT),(16,228)),[(0,0),(0,28)],0.),dst)
  for index,dst in zip((6,5),gather_inputs[4:6]):tt.copy(tt.pad(slots[index],[(0,0),(0,28)],0.),dst)
  tt.copy(tt.reshape(tt.pad(slots[3],[(0,0),(0,0),(0,11)],0.),(16,1024)),gather_inputs[6]);gather(0)
 def contact_reduce_and_limit_cost(self,values,free,direction):
  tt=self.tt;slots=[*values,free]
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
  for src,dst in zip(gather.outputs,reduce_inputs):tt.copy(tt.reshape(src,(832,64)),dst)
  contact_reduce(0);limit_gather(0)
 def limit_reduce_objective_select(self,values,free,direction):
  tt=self.tt;slots=[*values,free]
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
  for src,dst in zip(limit_gather.outputs,limit_inputs):tt.copy(tt.reshape(src,(832,64)),dst)
  limit_reduce(0);objective(0);selector()
 def finish(self,values,free,direction):
  tt=self.tt;slots=[*values,free]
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
  return Finish.__call__(self,values,free,direction,selector.output)
