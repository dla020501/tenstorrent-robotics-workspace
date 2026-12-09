"""Diagnostic stage boundaries only; same DD operations and FP64 finish."""
from .mujoco_dd_search_runtime import DeviceDDSearch
from .mujoco_dd_selected_finish_runtime import Finish
from .storage import ROOT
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
  tt.copy(tt.reshape(tt.pad(slots[3],[(0,0),(0,0),(0,11)],0.),(16,1024)),gather_inputs[6])
 def contact_cost(self,values,free,direction):
  self.gather(0)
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
 def finish_prepare(self,values,free,direction):
  tt=self.tt;b=self.b;inputs=[];selected=self.selector.output
  expected=((b,54),(b,54,54),(b,54),(b,64,5),(b,228,54),(b,228),(b,228),(b,54))
  for value,shape,width in zip([*values,free],expected,(64,64,64,16,64,256,256,64),strict=True):
   assert tuple(value.shape)==shape and value.dtype==tt.float32
   value=tt.to_layout(value,tt.ROW_MAJOR_LAYOUT)
   if len(shape)==3:value=tt.reshape(value,(shape[0]*shape[1],shape[2]))
   inputs.append(tt.pad(value,[(0,0),(0,width-shape[-1])],0.))
  assert tuple(direction.shape)==(b,128) and direction.dtype==tt.uint32
  assert tuple(selected.shape)==(b,8) and selected.dtype==tt.float32 and selected.layout==tt.ROW_MAJOR_LAYOUT
  if not hasattr(self,'profile_finish_inputs'):self.profile_finish_inputs=[tt.clone(v) for v in inputs]
  for src,dst in zip(inputs,self.profile_finish_inputs):tt.copy(src,dst)
 def finish_selected_conversion(self,values,free,direction):
  tt=self.tt;selected=self.selector.output
  cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.cores]);args=tt.RuntimeArgs();conversion=[selected,self.partials]
  for env,c in enumerate(self.cores):args[c.x][c.y]=[t.buffer_address() for t in conversion]+[env]
  kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_dd_selected_partials_reader.cpp'),core_ranges=cores,compile_time_args=[v for t in conversion for v in tt.TensorAccessorArgs(t).get_compile_time_args()],runtime_args=args,config=tt.ReaderConfigDescriptor())
  cb=tt.CBDescriptor(total_size=4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
  tt.generic_op(conversion,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
 def finish_kernel(self,values,free,direction):
  tt=self.tt;inputs=self.profile_finish_inputs
  tensors=[*inputs,direction,self.meta,*self.outputs,self.partials]
  accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
  for phase,points in (('finish_v2',self.cores),):
   cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in points]);args=tt.RuntimeArgs()
   for i,c in enumerate(points):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],i//4 if phase=='partial' else i,i%4 if phase=='partial' else 0]
   kernel=tt.KernelDescriptor(kernel_source=str(ROOT/f'tt_isaac/kernels/mujoco_newton_fp64_parallel_search_{phase}_cached.cpp'),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
   cb=tt.CBDescriptor(total_size=131072,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
   tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
  return self.outputs
