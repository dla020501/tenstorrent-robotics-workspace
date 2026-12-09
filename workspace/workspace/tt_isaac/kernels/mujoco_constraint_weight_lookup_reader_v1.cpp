#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr uint32_t weights[118]={0x0u,0x3f800000u,0x3d93369au,0x3d93369au,0x3e093156u,0x3e093156u,0x3e4ab190u,0x3e4ab190u,0x400b7a1bu,0x400b7a1bu,0x400b7a1bu,0x400b7a1bu,0x40983c95u,0x40983c95u,0x3e0923acu,0x3e0923acu,0x3e4aa827u,0x3e4aa827u,0x400b78f7u,0x400b78f7u,0x400b78f7u,0x400b78f7u,0x40983bcdu,0x40983bcdu,0x3e4c1b2fu,0x3e6723f6u,0x3e153e57u,0x3e153e57u,0x3e55165du,0x3e55165du,0x400bf39du,0x400bf39du,0x400bf39du,0x400bf39du,0x4098a103u,0x4098a103u,0x3e1545cfu,0x3e1545cfu,0x3e551a7au,0x3e551a7au,0x400bf427u,0x400bf427u,0x400bf427u,0x400bf427u,0x4098a170u,0x4098a170u,0x3de30235u,0x3de30235u,0x3e480b44u,0x3e480b44u,0x3f8261ffu,0x3f8261ffu,0x3fd8a1f4u,0x3fd8a1f4u,0x4076acf6u,0x4076acf6u,0x408c402fu,0x408c402fu,0x40b75013u,0x40b75013u,0x3d93369au,0x3d93369au,0x3e093156u,0x3e093156u,0x3e4ab190u,0x3e4ab190u,0x400b7a1bu,0x400b7a1bu,0x400b7a1bu,0x400b7a1bu,0x40983c95u,0x40983c95u,0x3e0923acu,0x3e0923acu,0x3e4aa827u,0x3e4aa827u,0x400b78f7u,0x400b78f7u,0x400b78f7u,0x400b78f7u,0x40983bcdu,0x40983bcdu,0x3e4c1b2fu,0x3e6723f6u,0x3e153e57u,0x3e153e57u,0x3e55165du,0x3e55165du,0x400bf39du,0x400bf39du,0x400bf39du,0x400bf39du,0x4098a103u,0x4098a103u,0x3e1545cfu,0x3e1545cfu,0x3e551a7au,0x3e551a7au,0x400bf427u,0x400bf427u,0x400bf427u,0x400bf427u,0x4098a170u,0x4098a170u,0x3de30235u,0x3de30235u,0x3e480b44u,0x3e480b44u,0x3f8261ffu,0x3f8261ffu,0x3fd8a1f4u,0x3fd8a1f4u,0x4076acf6u,0x4076acf6u,0x408c402fu,0x408c402fu,0x40b75013u,0x40b75013u};
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto input=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto output=TensorAccessor(a1,get_arg_val<uint32_t>(1));unsigned env=get_arg_val<uint32_t>(2);unsigned side=get_arg_val<uint32_t>(3);
 cb_reserve_back(0,3);unsigned base=get_write_ptr(0);
 for(unsigned r=0;r<64;r++){noc_async_read_page(env*64+r,input,base+r*64);}noc_async_read_barrier();
 const auto* ids=reinterpret_cast<const int32_t*>(base);auto* out=reinterpret_cast<uint32_t*>(base+4096);
 for(unsigned i=0;i<2048;i++){out[i]=0;}
 for(unsigned r=0;r<64;r++){
  int id=ids[r*16+side];if(id<0)id+=118;if(id<0)id=0;if(id>117)id=117;
  unsigned at=r/32*1024+(r%32/16)*512+(r%16)*16;out[at]=weights[id];
 }
 noc_async_write_page(env*2,output,base+4096);noc_async_write_page(env*2+1,output,base+8192);noc_async_write_barrier();cb_push_back(0,3);cb_pop_front(0,3);
}
