#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
}
void kernel_main(){
  const auto force=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto indices=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const auto status=TensorAccessor(a2,get_arg_val<uint32_t>(2));
  const auto full=TensorAccessor(a3,get_arg_val<uint32_t>(3));
  const auto result_status=TensorAccessor(a4,get_arg_val<uint32_t>(4));
  const unsigned env=get_arg_val<uint32_t>(5);
  cb_reserve_back(0,4);const uint32_t base=get_write_ptr(0);
  noc_async_read_page(env,force,base);noc_async_read_page(env,indices,base+1024);
  noc_async_read_page(env,status,base+1280);noc_async_read_barrier();
  const auto* stats=reinterpret_cast<const uint32_t*>(base+1280);
  auto* output=reinterpret_cast<uint32_t*>(base+4096);
  const auto* values=reinterpret_cast<const uint32_t*>(base);
  const auto* map=reinterpret_cast<const int32_t*>(base+1024);
  unsigned bad=stats[0] || stats[1]>64;
  for(unsigned i=0;i<stats[1] && i<64;i++)bad|=map[i]<0 || map[i]>=12495 || (i && map[i]<=map[i-1]);
  if(!bad)for(unsigned i=0;i<36+3*stats[1];i++)bad|=(values[i]&0x7f800000u)==0x7f800000u;
  auto* check=reinterpret_cast<uint32_t*>(base+1536);
  for(unsigned k=0;k<8;k++){check[k]=0;}
 check[0]=bad;check[1]=stats[1];
  for(unsigned page=0;page<147;page++){
    for(unsigned i=0;i<256;i++)output[i]=bad?0x7fc00000u:0;
    if(!bad){
      if(page==0)for(unsigned i=0;i<36;i++)output[i]=values[i];
      for(unsigned i=0;i<stats[1]&&i<64;i++){
        if(map[i]<0||map[i]>=12495)continue;
        for(unsigned k=0;k<3;k++){
          unsigned row=36+unsigned(map[i])*3+k;
          if(row/256==page)output[row%256]=values[36+i*3+k];
        }
      }
    }
    noc_async_write_page(env*147+page,full,base+4096);
    noc_async_write_barrier();
  }
  noc_async_write_page(env,result_status,base+1536);noc_async_write_barrier();
  cb_push_back(0,4);cb_pop_front(0,4);
}
