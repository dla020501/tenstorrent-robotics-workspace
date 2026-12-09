#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto input=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto output=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const unsigned first=get_arg_val<uint32_t>(2),stride=get_arg_val<uint32_t>(3),width=get_arg_val<uint32_t>(4),count=get_arg_val<uint32_t>(5),rows=width*count;
 cb_reserve_back(0,2);const unsigned base=get_write_ptr(0);auto* src=reinterpret_cast<const unsigned*>(base);auto* dst=reinterpret_cast<unsigned*>(base+4096);unsigned cached=0xffffffffu;
 for(unsigned tile=first;tile<(rows+31)/32;tile+=stride){
  for(unsigned i=0;i<1024;i++)dst[i]=0;
  for(unsigned row=0;row<32;row++){
   const unsigned at=tile*32+row;if(at>=rows)continue;const unsigned body=get_arg_val<uint32_t>(6+at/width),col=at%width,selected=(body/32)*((width+31)/32)+col/32;
   if(selected!=cached){noc_async_read_page(selected,input,base);noc_async_read_barrier();cached=selected;}
   unsigned value=src[((body%32)/16)*512+((col%32)/16)*256+(body%16)*16+col%16];if((value&0x7f800000u)==0)value=0;
   dst[(row/16)*512+(row%16)*16]=value;
  }
  noc_async_write_page(tile,output,base+4096);noc_async_write_barrier();
 }
 cb_push_back(0,2);cb_pop_front(0,2);
}
