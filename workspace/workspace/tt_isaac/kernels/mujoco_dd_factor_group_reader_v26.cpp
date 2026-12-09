#include "api/dataflow/dataflow_api.h"
#include "mujoco_dd_split_bits_v2.hpp"
namespace {inline double symmetric(double a,double b){union Bits{double d;uint64_t u;}x,y;x.d=a;y.d=b;if(x.u==y.u&&((x.u>>52)&2047)<2046)return a;return (a+b)*.5;}
inline unsigned at(unsigned r,unsigned c){return (r/32*2+c/32)*1024+(r%32/16)*512+(c%32/16)*256+(r%16)*16+c%16;}}
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto gradient=TensorAccessor(a1,get_arg_val<uint32_t>(1));const unsigned tile=get_arg_val<uint32_t>(2),env=tile/4,lane=tile%4;
 const auto peer=[&](unsigned i,uint32_t address){return get_noc_addr(get_arg_val<uint32_t>(3+2*i),get_arg_val<uint32_t>(4+2*i),address);};
 auto* initial=reinterpret_cast<volatile uint32_t*>(get_semaphore(0));auto* column_ready=reinterpret_cast<volatile uint32_t*>(get_semaphore(1));auto* rank_ready=reinterpret_cast<volatile uint32_t*>(get_semaphore(2));
 cb_reserve_back(30,16);const unsigned scratch=get_write_ptr(30),rawbase=scratch+36864;
 for(unsigned row=0;row<54;row++)noc_async_read_page(env*54+row,hi,rawbase+row*512);
 if(lane==0)noc_async_read_page(env,gradient,rawbase+27648);
 noc_async_read_barrier();const auto* raw=reinterpret_cast<const double*>(rawbase);auto* mh=reinterpret_cast<uint32_t*>(scratch);auto* ml=reinterpret_cast<uint32_t*>(scratch+16384);
 for(unsigned r=0;r<32;r++)for(unsigned c=0;c<32;c++){
  unsigned row=lane/2*32+r,col=lane%2*32+c,index=at(row,col);double v=row<54&&col<=row?symmetric(raw[row*64+col],raw[col*64+row]):0.;mujoco_dd_split_bits::split(v,mh[index],ml[index]);
 }
 if(lane==0){
  bool finite=true;const auto* words=reinterpret_cast<const uint32_t*>(rawbase);
  for(unsigned row=0;row<54;row++)for(unsigned col=0;col<54;col++){
   unsigned exponent=(words[2*(row*64+col)+1]>>20)&2047;
   if(exponent==2047)finite=false;
   else if(exponent==2046){union D{double d;uint64_t u;}v;v.d=symmetric(raw[row*64+col],raw[col*64+row]);if(((v.u>>52)&2047)==2047)finite=false;}
  }
  const auto* g=reinterpret_cast<const uint32_t*>(rawbase+27648);for(unsigned i=0;i<54;i++)if(((g[2*i+1]>>20)&2047)==2047)finite=false;
  mh[8320]=finite?1:0;
 }
 // Lane0 needs the first column before peers broadcast their updated lower tiles.
 if(lane==0)for(unsigned row=32;row<64;row++){unsigned index=at(row,0);double v=row<54?symmetric(raw[row*64],raw[row]):0.;mujoco_dd_split_bits::split(v,mh[index],ml[index]);}
 asm volatile("fence rw,rw" ::: "memory");cb_push_back(30,16);noc_semaphore_inc(peer(0,get_semaphore(0)),1);

 if(lane==1)return;
 if(lane==0)noc_semaphore_wait_min(initial,4);
 const auto* src=reinterpret_cast<const volatile uint32_t*>(scratch);
 for(unsigned pivot=0;pivot<54;pivot++){
  if(lane==0){
   cb_reserve_back(0,6);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));
   const unsigned d=at(pivot,pivot),dh=src[d],dl=src[4096+d];
   #pragma GCC unroll 4
   for(unsigned row=0;row<64;row++){unsigned x=at(row,pivot);out[row]=src[x];out[1024+row]=src[4096+x];out[2048+row]=dh;out[3072+row]=dl;out[4096+row]=row==pivot?0x3f800000:0;out[5120+row]=0;}
   cb_push_back(0,6);
  }
  noc_semaphore_wait_min(column_ready,pivot+1);
  if(lane!=1&&(pivot<32||lane==3)){
  cb_reserve_back(0,6);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));
  for(unsigned face=0;face<4;face++)for(unsigned group=0;group<8;group++){
   unsigned row0=lane/2*32+face/2*16+(group/2)*4,col0=lane%2*32+face%2*16+group%2;
   if(row0>=54||col0>=54||row0+3<=pivot||col0+14<=pivot||row0+3<col0)continue;
   unsigned ch[8],cl[8];
   #pragma GCC unroll 8
   for(unsigned cc=0;cc<8;cc++){ch[cc]=src[8192+col0+2*cc];cl[cc]=src[8256+col0+2*cc];}
   for(unsigned rr=0;rr<4;rr++){
    const unsigned row_hi=src[8192+row0+rr],row_lo=src[8256+row0+rr];
    #pragma GCC unroll 8
    for(unsigned cc=0;cc<8;cc++){
    unsigned index=face*256+((group/2)*4+rr)*16+group%2+2*cc;
    out[index]=src[lane*1024+index];out[1024+index]=src[(4+lane)*1024+index];out[2048+index]=row_hi;out[3072+index]=row_lo;out[4096+index]=ch[cc];out[5120+index]=cl[cc];
   }}
  }
  cb_push_back(0,6);}
  noc_semaphore_wait_min(rank_ready,3*(pivot+1));
 }
}
