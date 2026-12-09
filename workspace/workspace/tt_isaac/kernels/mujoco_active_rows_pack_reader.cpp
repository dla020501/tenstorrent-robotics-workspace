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
inline bool finite_bits(uint32_t v){return (v&0x7f800000u)!=0x7f800000u;}
}
void kernel_main(){
  const auto jac=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto weight=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const auto target=TensorAccessor(a2,get_arg_val<uint32_t>(2));
  const auto friction=TensorAccessor(a3,get_arg_val<uint32_t>(3));
  const auto pj=TensorAccessor(a4,get_arg_val<uint32_t>(4));
  const auto pd=TensorAccessor(a5,get_arg_val<uint32_t>(5));
  const auto pt=TensorAccessor(a6,get_arg_val<uint32_t>(6));
  const auto pf=TensorAccessor(a7,get_arg_val<uint32_t>(7));
  const auto indices=TensorAccessor(a8,get_arg_val<uint32_t>(8));
  const auto status=TensorAccessor(a9,get_arg_val<uint32_t>(9));
  cb_reserve_back(0,4);const uint32_t base=get_write_ptr(0);
  auto* map=reinterpret_cast<int32_t*>(base+4608);
  auto* stats=reinterpret_cast<uint32_t*>(base+4864);
  auto* wd=reinterpret_cast<uint32_t*>(base+5120);
  auto* wt=reinterpret_cast<uint32_t*>(base+6144);
  auto* zero=reinterpret_cast<uint32_t*>(base+8192);
  auto* ones=reinterpret_cast<uint32_t*>(base+8448);
  for(unsigned i=0;i<64;i++){map[i]=-1;zero[i]=0;}
  for(unsigned i=0;i<8;i++){stats[i]=0;ones[i]=0x3f800000u;}
  for(unsigned i=0;i<256;i++){wd[i]=0;wt[i]=0;}
  for(unsigned i=0;i<228;i++)noc_async_write_page(i,pj,base+8192);
  for(unsigned i=0;i<64;i++)noc_async_write_page(i,pf,base+8448);
  noc_async_write_barrier();
  unsigned dp=0xffffffffu,tp=0xffffffffu,count=0,bad=0;
  auto read_value=[&](const auto& accessor,unsigned row,unsigned& page,uint32_t address){
    unsigned next=row/256;
    if(next!=page){noc_async_read_page(next,accessor,address);noc_async_read_barrier();page=next;}
    return reinterpret_cast<const uint32_t*>(address)[row%256];
  };
  for(unsigned row=0;row<36;row++){
    noc_async_read_page(row,jac,base);noc_async_read_barrier();
    auto* values=reinterpret_cast<const uint32_t*>(base);
    for(unsigned k=0;k<54;k++)bad|=!finite_bits(values[k]);
    wd[row]=read_value(weight,row,dp,base+2048);wt[row]=read_value(target,row,tp,base+1024);
    bad|=!finite_bits(wd[row])|!finite_bits(wt[row]);
    noc_async_write_page(row,pj,base);noc_async_write_barrier();
  }
  for(unsigned contact=0;contact<12495;contact++){
    unsigned first=36+contact*3;uint32_t weights[3],targets[3];bool active=false;
    for(unsigned k=0;k<3;k++){
      weights[k]=read_value(weight,first+k,dp,base+2048);
      targets[k]=read_value(target,first+k,tp,base+1024);
      bad|=!finite_bits(weights[k])|!finite_bits(targets[k]);
      active|=(targets[k]&0x7fffffffu)!=0;
      noc_async_read_page(first+k,jac,base+k*256);
    }
    noc_async_read_page(contact,friction,base+4096);noc_async_read_barrier();
    for(unsigned k=0;k<3;k++)for(unsigned j=0;j<54;j++){
      uint32_t bits=reinterpret_cast<const uint32_t*>(base+k*256)[j];
      active|=(bits&0x7fffffffu)!=0;bad|=!finite_bits(bits);
    }
    for(unsigned j=0;j<5;j++)bad|=!finite_bits(reinterpret_cast<const uint32_t*>(base+4096)[j]);
    if(active){
      if(count<64){
        map[count]=contact;
        for(unsigned k=0;k<3;k++){
          unsigned row=36+count*3+k;wd[row]=weights[k];wt[row]=targets[k];
          noc_async_write_page(row,pj,base+k*256);
        }
        noc_async_write_page(count,pf,base+4096);noc_async_write_barrier();
      }
      count++;
    }
  }
  stats[0]=(count>64)||bad;stats[1]=count;stats[2]=bad;
  noc_async_write_page(0,pd,base+5120);noc_async_write_page(0,pt,base+6144);
  noc_async_write_page(0,indices,base+4608);noc_async_write_page(0,status,base+4864);
  noc_async_write_barrier();cb_push_back(0,4);cb_pop_front(0,4);
}
