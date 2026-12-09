#pragma GCC optimize ("Os", "fp-contract=off")
#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
void inert(double* r,const double* i,const double* v) {
 r[0]=i[0]*v[0]+i[3]*v[1]+i[4]*v[2]-i[8]*v[4]+i[7]*v[5];
 r[1]=i[3]*v[0]+i[1]*v[1]+i[5]*v[2]+i[8]*v[3]-i[6]*v[5];
 r[2]=i[4]*v[0]+i[5]*v[1]+i[2]*v[2]-i[7]*v[3]+i[6]*v[4];
 r[3]=i[8]*v[1]-i[7]*v[2]+i[9]*v[3];
 r[4]=i[6]*v[2]-i[8]*v[0]+i[9]*v[4];
 r[5]=i[7]*v[0]-i[6]*v[1]+i[9]*v[5];
}
}
void kernel_main() {
 const auto cdin=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto ciin=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const auto ints=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 const auto real=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const auto cout=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const auto mout=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 const unsigned env=get_arg_val<uint32_t>(6);
 cb_reserve_back(0,16);const uint32_t base=get_write_ptr(0);
 for(unsigned row=0;row<54;row++) {
  noc_async_read_page(env*54+row,cdin,base+row*64);
  noc_async_read_page(env*54+row,ciin,base+4096+row*64);
 }
 noc_async_read_page(0,ints,base+8192);noc_async_read_page(0,real,base+9216);noc_async_read_barrier();
 auto* meta=reinterpret_cast<const int*>(base+8192);
 auto* arm=reinterpret_cast<const double*>(base+9216);
 auto* cd=reinterpret_cast<double*>(base+10240);
 auto* crb=reinterpret_cast<double*>(base+13312);
 auto* mass=reinterpret_cast<double*>(base+18432);
 const auto* cif=reinterpret_cast<const float*>(base+4096);
 const auto* cdf=reinterpret_cast<const float*>(base);
 for(unsigned i=0;i<54;i++){
  for(unsigned j=0;j<6;j++)cd[6*i+j]=cdf[16*i+j];
  for(unsigned j=0;j<10;j++)crb[10*i+j]=cif[16*i+j];
 }
 for(int i=53;i>0;i--)if(meta[i]>0)
  for(unsigned j=0;j<10;j++)crb[10*meta[i]+j]+=crb[10*i+j];
 for(unsigned j=0;j<10;j++)crb[j]=0.;
 for(unsigned i=0;i<54*54;i++)mass[i]=0.;
 for(int i=0;i<54;i++){
  double buf[6];inert(buf,crb+10*meta[64+i],cd+6*i);
  mass[i*54+i]=arm[i];
  for(int j=i;j>=0;j=meta[128+j]){
   double value=0.;for(unsigned k=0;k<6;k++)value+=cd[6*j+k]*buf[k];
   mass[i*54+j]+=value;mass[j*54+i]=mass[i*54+j];
  }
 }
 auto* page=reinterpret_cast<float*>(base+43008);
 for(unsigned i=0;i<54;i++){
  for(unsigned j=0;j<16;j++)page[j]=j<10?float(crb[i*10+j]):0.f;
  noc_async_write_page(env*54+i,cout,base+43008);noc_async_write_barrier();
  for(unsigned j=0;j<64;j++)page[j]=j<54?float(mass[i*54+j]):0.f;
  noc_async_write_page(env*54+i,mout,base+43008);noc_async_write_barrier();
 }
 cb_push_back(0,16);cb_pop_front(0,16);
}
