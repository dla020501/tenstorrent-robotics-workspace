#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr int bodies[118]={0,1,2,2,3,3,4,4,5,5,5,5,6,6,7,7,8,8,9,9,9,9,10,10,11,12,13,13,14,14,15,15,15,15,16,16,17,17,18,18,19,19,19,19,20,20,21,21,22,22,23,23,24,24,25,25,26,26,27,27,28,28,29,29,30,30,31,31,31,31,32,32,33,33,34,34,35,35,35,35,36,36,37,38,39,39,40,40,41,41,41,41,42,42,43,43,44,44,45,45,45,45,46,46,47,47,48,48,49,49,50,50,51,51,52,52,53,53};
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto input=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto output=TensorAccessor(a1,get_arg_val<uint32_t>(1));unsigned env=get_arg_val<uint32_t>(2);
 cb_reserve_back(0,3);unsigned base=get_write_ptr(0);
 for(unsigned r=0;r<64;r++){noc_async_read_page(env*64+r,input,base+r*64);}noc_async_read_barrier();
 const auto* ids=reinterpret_cast<const int32_t*>(base);auto* out=reinterpret_cast<int32_t*>(base+4096);
 for(unsigned i=0;i<2048;i++){out[i]=0;}
 for(unsigned r=0;r<64;r++)for(unsigned side=0;side<2;side++){
  int id=ids[r*16+side];if(id<0)id+=118;if(id<0)id=0;if(id>117)id=117;
  unsigned at=r/32*1024+(r%32/16)*512+(r%16)*16+side;out[at]=bodies[id];
 }
 noc_async_write_page(env*2,output,base+4096);noc_async_write_page(env*2+1,output,base+8192);noc_async_write_barrier();cb_push_back(0,3);cb_pop_front(0,3);
}
