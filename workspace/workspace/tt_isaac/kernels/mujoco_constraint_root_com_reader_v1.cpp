#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr unsigned roots[118]={0,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28};
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
 const auto data=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto geom=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto output=TensorAccessor(a2,get_arg_val<uint32_t>(2));unsigned env=get_arg_val<uint32_t>(3),side=get_arg_val<uint32_t>(4);
 cb_reserve_back(0,4);unsigned base=get_write_ptr(0);
 for(unsigned i=0;i<54;i++)noc_async_read_page(env*54+i,data,base+i*64);
 for(unsigned i=0;i<64;i++)noc_async_read_page(env*64+i,geom,base+4096+i*64);
 noc_async_read_barrier();const auto* values=reinterpret_cast<const uint32_t*>(base);const auto* indices=reinterpret_cast<const int32_t*>(base+4096);auto* out=reinterpret_cast<uint32_t*>(base+8192);
 for(unsigned i=0;i<2048;i++)out[i]=0;
 for(unsigned row=0;row<64;row++){
  int id=indices[row*16+side];if(id<0)id+=118;if(id<0)id=0;if(id>117)id=117;unsigned root=roots[id];
  for(unsigned col=0;col<3;col++){unsigned value=values[root*16+col];if((value&0x7fffffffu)==0)value=0;unsigned at=row/32*1024+(row%32/16)*512+(row%16)*16+col;out[at]=value;}
 }
 noc_async_write_page(env*2,output,base+8192);noc_async_write_page(env*2+1,output,base+12288);noc_async_write_barrier();cb_push_back(0,4);cb_pop_front(0,4);
}
