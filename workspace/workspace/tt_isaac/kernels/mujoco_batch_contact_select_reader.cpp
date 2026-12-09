#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
}
void kernel_main(){
  const auto dist=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto mapping=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const auto status=TensorAccessor(a2,get_arg_val<uint32_t>(2));
  const unsigned env=get_arg_val<uint32_t>(3);
  cb_reserve_back(0,4);const uint32_t base=get_write_ptr(0);
  auto* map=reinterpret_cast<uint32_t*>(base+4096);
  auto* stats=reinterpret_cast<uint32_t*>(base+4352);
  for(unsigned i=0;i<64;i++)map[i]=0;
  for(unsigned i=0;i<8;i++)stats[i]=0;
  unsigned count=0,bad=0;
  // Original model has exactly zero margin. Compare IEEE bits to retain
  // negative subnormals and exclude both signed zeros without SFPU flushing.
  for(unsigned page=0;page<49;page++){
    noc_async_read_page(env*49+page,dist,base);noc_async_read_barrier();
    const auto* values=reinterpret_cast<const uint32_t*>(base);
    for(unsigned offset=0;offset<256;offset++){
      unsigned index=page*256+offset;if(index>=12495)break;
      uint32_t bits=values[offset];
      bool finite=(bits&0x7f800000u)!=0x7f800000u;
      bad|=!finite;
      if(finite && (bits&0x80000000u) && (bits&0x7fffffffu)){
        if(count<64)map[count]=index;
        count++;
      }
    }
  }
  stats[0]=(count>64)||bad;stats[1]=count;stats[2]=bad;
  noc_async_write_page(env,mapping,base+4096);
  noc_async_write_page(env,status,base+4352);
  noc_async_write_barrier();cb_push_back(0,4);cb_pop_front(0,4);
}
