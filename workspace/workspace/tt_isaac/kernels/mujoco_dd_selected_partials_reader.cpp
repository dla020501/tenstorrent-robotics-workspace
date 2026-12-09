#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto selected=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto partials=TensorAccessor(a1,get_arg_val<uint32_t>(1));const unsigned env=get_arg_val<uint32_t>(2);
 cb_reserve_back(0,1);const unsigned base=get_write_ptr(0);noc_async_read_page(env,selected,base);noc_async_read_barrier();const auto* s=reinterpret_cast<const float*>(base);const auto* bits=reinterpret_cast<const uint32_t*>(base);auto* out=reinterpret_cast<double*>(base+128);
 for(unsigned i=0;i<64;i++){out[i]=0.;}
 bool valid=s[4]==0.f&&s[2]>=0.f&&s[2]<=51.f;
 for(unsigned i=0;i<4;i++){valid=valid&&((bits[i]&0x7f800000u)!=0x7f800000u);}
 out[0]=double(s[0])+double(s[1]);out[1]=double(s[2]);out[2]=double(s[3]);out[3]=1.;out[4]=valid?0.:1.;
 for(unsigned lane=0;lane<4;lane++){noc_async_write_page(env*4+lane,partials,base+128+lane*128);}
 noc_async_write_barrier();
}
