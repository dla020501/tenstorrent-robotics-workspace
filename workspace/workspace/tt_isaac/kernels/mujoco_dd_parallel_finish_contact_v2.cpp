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
 noc_async_read_page(env,acc,base);for(unsigned r=0;r<54;r++)noc_async_read_page(env*54+r,mass,base+256+r*256);
 noc_async_read_page(env,smooth,base+14080);for(unsigned r=0;r<64;r++)noc_async_read_page(env*64+r,friction,base+14336+r*64);
 for(unsigned r=0;r<228;r++)noc_async_read_page(env*228+r,jac,base+18432+r*256);
 noc_async_read_page(env,weight,base+76800);noc_async_read_page(env,target,base+77824);noc_async_read_page(0,meta,base+78848);noc_async_read_page(env,free_acc,base+78912);noc_async_read_page(env,direction,base+79360);noc_async_read_barrier();
 const auto* a=reinterpret_cast<const float*>(base);const auto* m=reinterpret_cast<const float*>(base+256);const auto* s=reinterpret_cast<const float*>(base+14080);const auto* f=reinterpret_cast<const float*>(base+14336);const auto* j=reinterpret_cast<const float*>(base+18432);const auto* d=reinterpret_cast<const float*>(base+76800);const auto* t=reinterpret_cast<const float*>(base+77824);const auto* metadata=reinterpret_cast<const double*>(base+78848);const auto* free=reinterpret_cast<const float*>(base+78912);const auto* dir=reinterpret_cast<const double*>(base+79360);auto* raw=reinterpret_cast<double*>(base+81920);
 for(unsigned i=0;i<4;i++){noc_async_read_page(env*4+i,partials,base+88064+i*128);}
 noc_async_read_barrier();
 double best=0.,best_alpha=0.;unsigned best_index=0;
 const bool selected=mujoco_newton_fp64_parallel_search::select(reinterpret_cast<const double*>(base+88064),4,best,best_index,best_alpha);
 (void)acc;(void)mass;(void)smooth;(void)friction;(void)jac;(void)weight;(void)target;(void)free_acc;(void)a;(void)m;(void)s;(void)f;(void)j;(void)d;(void)t;(void)metadata;(void)free;(void)accout;(void)forceout;(void)reactionout;(void)best;(void)best_alpha;(void)best_index;
 bool valid=selected&&dir[54]==54.;for(unsigned i=0;i<54;i++)valid=valid&&isfinite(dir[i]);
 if(valid){
 const float* a_source=a;double* scratch=reinterpret_cast<double*>(base+90112);
 using namespace mujoco_newton_fp64_parallel_search;
 const double impratio=metadata[0];
 double* a=scratch;double* value=scratch+128;for(unsigned i=0;i<54;i++)a[i]=double(a_source[i]);
 for(unsigned i=0;i<400;i++)raw[i]=0.;
 for(unsigned j=0;j<54;j++)raw[j]=a[j]+best_alpha*dir[j];
 for(unsigned r=0;r<228;r++){if(inactive_contact_row(r,d)){value[r]=0.;continue;}double s=0.;for(unsigned col=0;col<54;col++)if(j[r*64+col]!=0.f)s+=double(j[r*64+col])*raw[col];value[r]=s-double(t[r]);}
 double cost=0.;double* force=raw+64;double* reaction=raw+320;(void)reaction;
 for(unsigned r=0;r<36;r++){if(value[r]<0.){force[r]=-double(d[r])*value[r];cost+=.5*double(d[r])*value[r]*value[r];}}
 for(unsigned c=0;c<64;c++){
  const unsigned row=36+3*c;if(d[row]==0.f&&d[row+1]==0.f&&d[row+2]==0.f)continue;const double f0=double(f[c*16]),f1=double(f[c*16+1]),mu=f0/sqrt(impratio),u[3]={value[row]*mu,value[row+1]*f0,value[row+2]*f1};const Region zone=region(u,mu);
  if(zone.bottom){for(unsigned i=0;i<3;i++){force[row+i]=-double(d[row+i])*value[row+i];cost+=.5*double(d[row+i])*value[row+i]*value[row+i];}}
  if(zone.middle){const double dm=double(d[row])/maximum(mu*mu*(1.+mu*mu),1e-15),residual=zone.n-mu*zone.t,normal=-dm*residual*mu;force[row]+=normal;force[row+1]+=-normal/zone.t*u[1]*f0;force[row+2]+=-normal/zone.t*u[2]*f1;cost+=.5*dm*residual*residual;}
 }
 raw[384]=cost;raw[386]=best;raw[387]=double(best_index);raw[388]=best_alpha;
 }else{for(unsigned i=0;i<400;i++)raw[i]=NAN;}
 noc_async_write_page(env,rawout,base+81920);noc_async_write_barrier();
 cb_push_back(0,32);cb_pop_front(0,32);
}
