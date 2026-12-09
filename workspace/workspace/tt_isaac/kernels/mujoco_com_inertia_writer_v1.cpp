#include "api/dataflow/dataflow_api.h"
void kernel_main(){constexpr auto a=TensorAccessorArgs<0>();const auto output=TensorAccessor(a,get_arg_val<uint32_t>(0));unsigned env=get_arg_val<uint32_t>(1);cb_reserve_back(31,2);unsigned base=get_write_ptr(31);auto* out=reinterpret_cast<uint32_t*>(base);for(unsigned i=0;i<2048;i++){out[i]=0;}
for(unsigned k=0;k<10;k++){cb_wait_front(1,1);const auto* v=reinterpret_cast<const uint32_t*>(get_read_ptr(1));for(unsigned r=0;r<54;r++){unsigned at=r/32*1024+(r%32/16)*512+r%16*16+k;out[at]=v[r];}cb_pop_front(1,1);}
noc_async_write_page(env*2,output,base);noc_async_write_page(env*2+1,output,base+4096);noc_async_write_barrier();cb_push_back(31,2);cb_pop_front(31,2);}
