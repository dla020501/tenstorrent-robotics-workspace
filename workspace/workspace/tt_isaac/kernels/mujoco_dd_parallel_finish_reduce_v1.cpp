#include "api/dataflow/dataflow_api.h"
#include "mujoco_newton_fp64_parallel_search_v3.hpp"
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
constexpr auto a12=TensorAccessorArgs<a11.next_compile_time_args_offset()>();
constexpr auto a13=TensorAccessorArgs<a12.next_compile_time_args_offset()>();
constexpr auto a14=TensorAccessorArgs<a13.next_compile_time_args_offset()>();
constexpr auto a15=TensorAccessorArgs<a14.next_compile_time_args_offset()>();
constexpr auto a16=TensorAccessorArgs<a15.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto acc=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto mass=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const auto smooth=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 const auto friction=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const auto jac=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const auto weight=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 const auto target=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 const auto free_acc=TensorAccessor(a7,get_arg_val<uint32_t>(7));
 const auto direction=TensorAccessor(a8,get_arg_val<uint32_t>(8));
 const auto meta=TensorAccessor(a9,get_arg_val<uint32_t>(9));
 const auto rawout=TensorAccessor(a10,get_arg_val<uint32_t>(10));
 const auto accout=TensorAccessor(a11,get_arg_val<uint32_t>(11));
 const auto forceout=TensorAccessor(a12,get_arg_val<uint32_t>(12));
 const auto reactionout=TensorAccessor(a13,get_arg_val<uint32_t>(13));
 const auto flagsout=TensorAccessor(a14,get_arg_val<uint32_t>(14));
 const auto partials=TensorAccessor(a15,get_arg_val<uint32_t>(15));
 const auto rows=TensorAccessor(a16,get_arg_val<uint32_t>(16));
 const unsigned env=get_arg_val<uint32_t>(17),lane=get_arg_val<uint32_t>(18);(void)rows;(void)lane;cb_reserve_back(0,32);const uint32_t base=get_write_ptr(0);
 noc_async_read_page(env,flagsout,base+87552);noc_async_read_barrier();auto* flags=reinterpret_cast<uint32_t*>(base+87552);
 if(flags[0]){cb_push_back(0,32);cb_pop_front(0,32);return;}
 noc_async_read_page(0,meta,base+78848);noc_async_read_page(env,direction,base+79360);noc_async_read_barrier();
 const auto* a=reinterpret_cast<const float*>(base);const auto* m=reinterpret_cast<const float*>(base+256);const auto* s=reinterpret_cast<const float*>(base+14080);const auto* f=reinterpret_cast<const float*>(base+14336);const auto* j=reinterpret_cast<const float*>(base+18432);const auto* d=reinterpret_cast<const float*>(base+76800);const auto* t=reinterpret_cast<const float*>(base+77824);const auto* metadata=reinterpret_cast<const double*>(base+78848);const auto* free=reinterpret_cast<const float*>(base+78912);const auto* dir=reinterpret_cast<const double*>(base+79360);auto* raw=reinterpret_cast<double*>(base+81920);
 for(unsigned i=0;i<4;i++){noc_async_read_page(env*4+i,partials,base+88064+i*128);}
 noc_async_read_barrier();
 double best=0.,best_alpha=0.;unsigned best_index=0;
 const bool selected=mujoco_newton_fp64_parallel_search::select(reinterpret_cast<const double*>(base+88064),4,best,best_index,best_alpha);
 (void)acc;(void)mass;(void)smooth;(void)friction;(void)jac;(void)weight;(void)target;(void)free_acc;(void)a;(void)m;(void)s;(void)f;(void)j;(void)d;(void)t;(void)metadata;(void)free;(void)accout;(void)forceout;(void)reactionout;(void)best;(void)best_alpha;(void)best_index;
 bool valid=selected&&dir[54]==54.;for(unsigned i=0;i<54;i++)valid=valid&&isfinite(dir[i]);
 noc_async_read_page(env,rawout,base+81920);for(unsigned k=0;k<4;k++)noc_async_read_page(env*4+k,rows,base+90112+k*768);noc_async_read_barrier();
 for(unsigned i=0;i<16;i++)flags[i]=0;
 if(valid){
  const auto* terms=reinterpret_cast<const double*>(base+90112);double norm2=0.,mass2=0.,smooth2=0.,reaction2=0.,cost=raw[384];
  for(unsigned i=0;i<54;i++){const double* x=terms+(i/14)*96+(i%14)*6;raw[320+i]=x[0];norm2+=x[1];mass2+=x[2];smooth2+=x[3];reaction2+=x[4];cost+=x[5];}
  using namespace mujoco_newton_fp64_parallel_search;
  const double norm=sqrt(norm2),balance=maximum(1.,maximum(sqrt(mass2),maximum(sqrt(smooth2),sqrt(reaction2))));
  const bool done=norm/metadata[1]<metadata[2]||((-best)/metadata[1]<metadata[2]&&norm/balance<1e-4);
  raw[384]=cost;raw[385]=norm;raw[389]=done?1.:0.;flags[0]=done?1:0;
 }else{flags[1]=1;for(unsigned i=0;i<400;i++)raw[i]=NAN;}
 auto* outa=reinterpret_cast<float*>(base+86016);auto* outf=reinterpret_cast<float*>(base+86272);auto* outr=reinterpret_cast<float*>(base+87296);
 for(unsigned i=0;i<64;i++){outa[i]=i<54?float(raw[i]):0.f;outr[i]=i<54?float(raw[320+i]):0.f;}
 for(unsigned i=0;i<256;i++)outf[i]=i<228?float(raw[64+i]):0.f;
 noc_async_write_page(env,rawout,base+81920);noc_async_write_page(env,accout,base+86016);noc_async_write_page(env,forceout,base+86272);noc_async_write_page(env,reactionout,base+87296);noc_async_write_page(env,flagsout,base+87552);noc_async_write_barrier();
 cb_push_back(0,32);cb_pop_front(0,32);
}
