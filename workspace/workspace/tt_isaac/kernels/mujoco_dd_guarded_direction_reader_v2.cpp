#include "api/dataflow/dataflow_api.h"
#include "mujoco_precision_implicit.hpp"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto input=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto gradient=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto output=TensorAccessor(a2,get_arg_val<uint32_t>(2));const auto rawout=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const auto status=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const unsigned env=get_arg_val<uint32_t>(5),lane=get_arg_val<uint32_t>(6),lanes=get_arg_val<uint32_t>(7);
 const auto peer=[&](unsigned i,uint32_t address){return get_noc_addr(get_arg_val<uint32_t>(8+2*i),get_arg_val<uint32_t>(9+2*i),address);};
 cb_reserve_back(0,32);const uint32_t base=get_write_ptr(0);
 noc_async_read_page(env,status,base);noc_async_read_page(env,rawout,base+64);noc_async_read_barrier();
 const auto* state=reinterpret_cast<const uint32_t*>(base);const auto* candidate=reinterpret_cast<const uint32_t*>(base+64);bool fallback=state[0]!=54||state[2]!=0;
 for(unsigned i=0;i<54;i++)if(((candidate[2*i+1]>>20)&2047)==2047)fallback=true;
 auto* ready=reinterpret_cast<volatile uint32_t*>(get_semaphore(0));auto* release=reinterpret_cast<volatile uint32_t*>(get_semaphore(1));auto* finished=reinterpret_cast<volatile uint32_t*>(get_semaphore(2));
 if(fallback)for(unsigned j=0;j<54;j++){*reinterpret_cast<volatile uint32_t*>(base+86016+j*16)=0;}
 noc_semaphore_inc(peer(0,get_semaphore(0)),1);
 if(lane==0){noc_semaphore_wait(ready,lanes);for(unsigned k=0;k<lanes;k++){noc_semaphore_inc(peer(k,get_semaphore(1)),1);}}
 noc_semaphore_wait(release,1);
 if(lane==0){auto* flag=reinterpret_cast<uint32_t*>(base+131008);for(unsigned i=0;i<16;i++)flag[i]=i<8?state[i]:0;flag[3]=fallback?1:0;noc_async_write_page(env,status,base+131008);noc_async_write_barrier();}
 if(!fallback){cb_push_back(0,32);cb_pop_front(0,32);return;}
 for(unsigned row=0;row<54;row++){noc_async_read_page(env*54+row,input,base+row*512);}
 noc_async_read_page(env,gradient,base+28672);noc_async_read_barrier();
 const auto* a=reinterpret_cast<const double*>(base);const auto* g=reinterpret_cast<const double*>(base+28672);auto* out=reinterpret_cast<float*>(base+29184);auto* raw=reinterpret_cast<double*>(base+29696);auto* matrix=reinterpret_cast<double*>(base+32768);auto* payload=reinterpret_cast<double*>(base+88064);
 bool finite=true;for(unsigned i=0;i<64;i++){raw[i]=0.;}
 for(unsigned i=0;i<54;i++){raw[i]=-double(g[i]);finite=finite&&isfinite(raw[i]);for(unsigned j=0;j<54;j++){double value=(double(a[i*64+j])+double(a[j*64+i]))*.5;matrix[i*54+j]=value;finite=finite&&isfinite(value);}}
 int rank=finite?54:0;
 if(finite){
  for(unsigned j=0;j<54;j++){
   if(j%lanes==lane){
    double diagonal=matrix[j*55];if(j){diagonal-=mujoco_precision_implicit::mju_dot(matrix+j*54,matrix+j*54,j);}
    const bool corrected=diagonal<1e-15;if(corrected){diagonal=1e-15;}
    matrix[j*55]=mujoco_precision_implicit::mju_sqrt(diagonal);
    for(unsigned k=0;k<54;k++){payload[k]=matrix[j*54+k];}payload[54]=1/matrix[j*55];payload[55]=corrected?1.:0.;
    for(unsigned k=0;k<lanes;k++){noc_async_write(base+88064,peer(k,base+57344+j*512),448);}noc_async_write_barrier();
    for(unsigned k=0;k<lanes;k++){noc_semaphore_inc(peer(k,base+86016+j*16),1);}
   }
   noc_semaphore_wait(reinterpret_cast<volatile uint32_t*>(base+86016+j*16),1);
   const auto* pivot=reinterpret_cast<const double*>(base+57344+j*512);rank-=int(pivot[55]);
   for(unsigned i=j+1;i<54;i++){if(i%lanes==lane){matrix[i*54+j]=(matrix[i*54+j]-mujoco_precision_implicit::mju_dot(matrix+i*54,pivot,j))*pivot[54];}}
  }
  if(lane!=0){for(unsigned i=lane;i<54;i+=lanes){noc_async_write(base+32768+i*432,peer(0,base+32768+i*432),432);}noc_async_write_barrier();}
  noc_semaphore_inc(peer(0,get_semaphore(2)),1);
  if(lane==0){noc_semaphore_wait(finished,lanes);if(rank==54){mujoco_precision_implicit::mju_cholSolve(raw,matrix,raw,54);}}
 }
 if(lane==0){
  if(rank!=54){for(unsigned i=0;i<54;i++){raw[i]=NAN;}}raw[54]=double(rank);
  for(unsigned i=0;i<64;i++){out[i]=i<54?float(raw[i]):0.f;}
  noc_async_write_page(env,output,base+29184);noc_async_write_page(env,rawout,base+29696);noc_async_write_barrier();
 }
 cb_push_back(0,32);cb_pop_front(0,32);
}
