#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();constexpr auto a7=TensorAccessorArgs<a6.next_compile_time_args_offset()>();constexpr auto a8=TensorAccessorArgs<a7.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto d=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto p=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto f=TensorAccessor(a2,get_arg_val<uint32_t>(2));const auto counts=TensorAccessor(a3,get_arg_val<uint32_t>(3));const auto flags=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const auto od=TensorAccessor(a5,get_arg_val<uint32_t>(5));const auto op=TensorAccessor(a6,get_arg_val<uint32_t>(6));const auto of=TensorAccessor(a7,get_arg_val<uint32_t>(7));const auto status=TensorAccessor(a8,get_arg_val<uint32_t>(8));
 const unsigned env=get_arg_val<uint32_t>(9),group=get_arg_val<uint32_t>(10),start=get_arg_val<uint32_t>(11),pairs=get_arg_val<uint32_t>(12),slots=get_arg_val<uint32_t>(13),capacity=get_arg_val<uint32_t>(14),mode=get_arg_val<uint32_t>(15);
 cb_reserve_back(0,4);const uint32_t base=get_write_ptr(0);noc_async_read_page(env,flags,base);noc_async_read_page(env,status,base+896);noc_async_read_barrier();
 const auto* active=reinterpret_cast<const unsigned*>(base);auto* check=reinterpret_cast<unsigned*>(base+896);
 if(active[group]){
  const auto* distance=reinterpret_cast<const unsigned*>(base+1024);const auto* position=reinterpret_cast<const unsigned*>(base+2048);const auto* rotation=reinterpret_cast<const unsigned*>(base+4096);const auto* diagnostic=reinterpret_cast<const unsigned*>(base+8192);
  auto* staging=reinterpret_cast<unsigned*>(base+8320);
  for(unsigned i=0;i<16*32;i++)staging[i]=0;
  unsigned pending=0;
  for(unsigned pair=0;pair<pairs;pair++){
   const unsigned src=env*pairs+pair;noc_async_read_page(src,d,base+1024);noc_async_read_page(src,p,base+2048);noc_async_read_page(src,f,base+4096);noc_async_read_page(src,counts,base+8192);noc_async_read_barrier();
   unsigned bad=diagnostic[0]>capacity;if(mode)bad|=diagnostic[1]!=0;if(mode==2)bad|=diagnostic[9]!=0;
   for(unsigned s=0;s<slots;s++){
    const unsigned slot_base=base+8320+pending*128;auto* dout=reinterpret_cast<unsigned*>(slot_base);auto* pout=reinterpret_cast<unsigned*>(slot_base+32);auto* fout=reinterpret_cast<unsigned*>(slot_base+64);
    dout[0]=distance[s];bad|=(dout[0]&0x7f800000u)==0x7f800000u;
    for(unsigned k=0;k<3;k++){pout[k]=position[s*3+k];bad|=(pout[k]&0x7f800000u)==0x7f800000u;}
    for(unsigned k=0;k<9;k++){fout[k]=rotation[s*9+k];bad|=(fout[k]&0x7f800000u)==0x7f800000u;}
    const unsigned dst=env*12495+start+pair*slots+s;noc_async_write_page(dst,od,slot_base);noc_async_write_page(dst,op,slot_base+32);noc_async_write_page(dst,of,slot_base+64);
    if(++pending==16){noc_async_write_barrier();pending=0;}
   }
   if(bad){check[0]=1;check[1]=group;}
  }
  noc_async_write_barrier();
  noc_async_write_page(env,status,base+896);noc_async_write_barrier();
 }
 cb_push_back(0,4);cb_pop_front(0,4);
}
