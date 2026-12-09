#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();
constexpr auto a7=TensorAccessorArgs<a6.next_compile_time_args_offset()>();
constexpr auto a8=TensorAccessorArgs<a7.next_compile_time_args_offset()>();
constexpr auto a9=TensorAccessorArgs<a8.next_compile_time_args_offset()>();
constexpr auto a10=TensorAccessorArgs<a9.next_compile_time_args_offset()>();
constexpr auto a11=TensorAccessorArgs<a10.next_compile_time_args_offset()>();
}
// Keep every DMA scratch destination on a 128-byte boundary.
void kernel_main(){
 const auto dist=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto pos=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const auto frame=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 const auto meta=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const auto mapping=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const auto status=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 const auto out_dist=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 const auto out_pos=TensorAccessor(a7,get_arg_val<uint32_t>(7));
 const auto out_frame=TensorAccessor(a8,get_arg_val<uint32_t>(8));
 const auto out_meta=TensorAccessor(a9,get_arg_val<uint32_t>(9));
 const auto out_geom=TensorAccessor(a10,get_arg_val<uint32_t>(10));
 const auto out_status=TensorAccessor(a11,get_arg_val<uint32_t>(11));
 const unsigned env=get_arg_val<uint32_t>(12);
 cb_reserve_back(0,4);const uint32_t base=get_write_ptr(0);
 noc_async_read_page(env,mapping,base);noc_async_read_page(env,status,base+256);noc_async_read_barrier();
 const auto* ids=reinterpret_cast<const unsigned*>(base);
 const auto* flags=reinterpret_cast<const unsigned*>(base+256);
 auto* check=reinterpret_cast<unsigned*>(base+512);
 auto* distances=reinterpret_cast<unsigned*>(base+1024);
 auto* position=reinterpret_cast<unsigned*>(base+2048);
 auto* rotation=reinterpret_cast<unsigned*>(base+2176);
 auto* parameters=reinterpret_cast<unsigned*>(base+2304);
 auto* distance_out=reinterpret_cast<unsigned*>(base+2560);
 auto* params_out=reinterpret_cast<unsigned*>(base+2688);
 auto* geom_out=reinterpret_cast<unsigned*>(base+2816);
 unsigned bad=flags[0] || flags[1]>64;
 for(unsigned k=0;k<8;++k)check[k]=0;
 check[1]=flags[1];
 for(unsigned i=0;i<64;++i){
   unsigned id=i<flags[1]?ids[i]:0;
   bad|=id>=12495;
   unsigned value=0;
   if(!bad){
     noc_async_read_page(env*49+id/256,dist,base+1024);
     noc_async_read_page(env*12495+id,pos,base+2048);
     noc_async_read_page(env*12495+id,frame,base+2176);
     noc_async_read_page(id,meta,base+2304);noc_async_read_barrier();
     value=distances[id%256];
     if(i<flags[1]){
       bad|=(value&0x7f800000u)==0x7f800000u;
       for(unsigned k=0;k<3;++k)bad|=(position[k]&0x7f800000u)==0x7f800000u;
       for(unsigned k=0;k<9;++k)bad|=(rotation[k]&0x7f800000u)==0x7f800000u;
     }
   }
   for(unsigned k=0;k<8;++k)distance_out[k]=geom_out[k]=0;
   for(unsigned k=0;k<16;++k)params_out[k]=0;
   if(bad){
     distance_out[0]=0x7fc00000u;
     for(unsigned k=0;k<8;++k)position[k]=0x7fc00000u;
     for(unsigned k=0;k<16;++k)rotation[k]=params_out[k]=0x7fc00000u;
   }else{
     distance_out[0]=value;
     for(unsigned k=0;k<15;++k)params_out[k]=parameters[k];
     geom_out[0]=parameters[15];geom_out[1]=parameters[16];
   }
   noc_async_write_page(env*64+i,out_dist,base+2560);
   noc_async_write_page(env*64+i,out_pos,base+2048);
   noc_async_write_page(env*64+i,out_frame,base+2176);
   noc_async_write_page(env*64+i,out_meta,base+2688);
   noc_async_write_page(env*64+i,out_geom,base+2816);noc_async_write_barrier();
 }
 check[0]=bad;noc_async_write_page(env,out_status,base+512);noc_async_write_barrier();
 cb_push_back(0,4);cb_pop_front(0,4);
}
