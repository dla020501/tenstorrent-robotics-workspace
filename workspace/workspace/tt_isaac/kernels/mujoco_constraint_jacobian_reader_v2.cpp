#include "api/dataflow/dataflow_api.h"
void kernel_main(){
constexpr unsigned roots[118]={0,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28};
constexpr uint32_t masks[118][2]={{0u,0u},
{63u,0u},
{4032u,0u},
{4032u,0u},
{8128u,0u},
{8128u,0u},
{16320u,0u},
{16320u,0u},
{32704u,0u},
{32704u,0u},
{32704u,0u},
{32704u,0u},
{32704u,0u},
{32704u,0u},
{36800u,0u},
{36800u,0u},
{102336u,0u},
{102336u,0u},
{233408u,0u},
{233408u,0u},
{233408u,0u},
{233408u,0u},
{233408u,0u},
{233408u,0u},
{4032u,0u},
{4032u,0u},
{266176u,0u},
{266176u,0u},
{790464u,0u},
{790464u,0u},
{1839040u,0u},
{1839040u,0u},
{1839040u,0u},
{1839040u,0u},
{1839040u,0u},
{1839040u,0u},
{2101184u,0u},
{2101184u,0u},
{6295488u,0u},
{6295488u,0u},
{14684096u,0u},
{14684096u,0u},
{14684096u,0u},
{14684096u,0u},
{14684096u,0u},
{14684096u,0u},
{4032u,0u},
{4032u,0u},
{16781248u,0u},
{16781248u,0u},
{50335680u,0u},
{50335680u,0u},
{117444544u,0u},
{117444544u,0u},
{251662272u,0u},
{251662272u,0u},
{520097728u,0u},
{520097728u,0u},
{1056968640u,0u},
{1056968640u,0u},
{3221225472u,15u},
{3221225472u,15u},
{3221225472u,31u},
{3221225472u,31u},
{3221225472u,63u},
{3221225472u,63u},
{3221225472u,127u},
{3221225472u,127u},
{3221225472u,127u},
{3221225472u,127u},
{3221225472u,127u},
{3221225472u,127u},
{3221225472u,143u},
{3221225472u,143u},
{3221225472u,399u},
{3221225472u,399u},
{3221225472u,911u},
{3221225472u,911u},
{3221225472u,911u},
{3221225472u,911u},
{3221225472u,911u},
{3221225472u,911u},
{3221225472u,15u},
{3221225472u,15u},
{3221225472u,1039u},
{3221225472u,1039u},
{3221225472u,3087u},
{3221225472u,3087u},
{3221225472u,7183u},
{3221225472u,7183u},
{3221225472u,7183u},
{3221225472u,7183u},
{3221225472u,7183u},
{3221225472u,7183u},
{3221225472u,8207u},
{3221225472u,8207u},
{3221225472u,24591u},
{3221225472u,24591u},
{3221225472u,57359u},
{3221225472u,57359u},
{3221225472u,57359u},
{3221225472u,57359u},
{3221225472u,57359u},
{3221225472u,57359u},
{3221225472u,15u},
{3221225472u,15u},
{3221225472u,65551u},
{3221225472u,65551u},
{3221225472u,196623u},
{3221225472u,196623u},
{3221225472u,458767u},
{3221225472u,458767u},
{3221225472u,983055u},
{3221225472u,983055u},
{3221225472u,2031631u},
{3221225472u,2031631u},
{3221225472u,4128783u},
{3221225472u,4128783u}};
constexpr auto a0=TensorAccessorArgs<0>();const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto t2=TensorAccessor(a2,get_arg_val<uint32_t>(2));
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();const auto t3=TensorAccessor(a3,get_arg_val<uint32_t>(3));
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();const auto t4=TensorAccessor(a4,get_arg_val<uint32_t>(4));
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();const auto t5=TensorAccessor(a5,get_arg_val<uint32_t>(5));
unsigned core=get_arg_val<uint32_t>(6),env=core/4,lane=core%4;
cb_reserve_back(30,8);unsigned base=get_write_ptr(30);
for(unsigned r=0;r<54;r++){noc_async_read_page(env*54+r,t0,base+0+r*64);}
for(unsigned r=0;r<54;r++){noc_async_read_page(env*54+r,t1,base+3456+r*64);}
for(unsigned r=0;r<64;r++){noc_async_read_page(env*64+r,t2,base+6912+r*64);}
for(unsigned r=0;r<192;r++){noc_async_read_page(env*192+r,t3,base+11008+r*64);}
for(unsigned r=0;r<64;r++){noc_async_read_page(env*64+r,t4,base+23296+r*64);}
noc_async_read_page(env,t5,base+27392);
noc_async_read_barrier();
const auto* root=reinterpret_cast<const uint32_t*>(base+0);
const auto* cdof=reinterpret_cast<const uint32_t*>(base+3456);
const auto* pos=reinterpret_cast<const uint32_t*>(base+6912);
const auto* frame=reinterpret_cast<const uint32_t*>(base+11008);
const auto* geom=reinterpret_cast<const uint32_t*>(base+23296);
const auto* active=reinterpret_cast<const uint32_t*>(base+27392);
for(unsigned tile=lane;tile<12;tile+=4){
 cb_reserve_back(0,22);unsigned dst=get_write_ptr(0);auto* out=reinterpret_cast<uint32_t*>(dst);
 for(unsigned c=0;c<32;c++){
  unsigned dof=tile%2*32+c,at=c/16*256+c%16;
  for(unsigned k=0;k<6;k++){out[k*1024+at]=dof<54?cdof[dof*16+k]:0;}
 }
 for(unsigned r=0;r<32;r++){
  unsigned row=tile/2*32+r,contact=row/3,axis=row%3,at=r/16*512+r%16*16;
  int ids[2];for(unsigned side=0;side<2;side++){int id=static_cast<int32_t>(geom[contact*16+side]);if(id<0)id+=118;if(id<0)id=0;if(id>117)id=117;ids[side]=id;}
  for(unsigned k=0;k<3;k++){
   out[(6+k)*1024+at]=pos[contact*16+k];
   for(unsigned side=0;side<2;side++){unsigned v=root[roots[ids[side]]*16+k];if((v&0x7fffffffu)==0)v=0;out[(9+side*3+k)*1024+at]=v;}
   out[(17+k)*1024+at]=frame[(contact*3+axis)*16+k];
  }
  out[20*1024+at]=active[contact];
  for(unsigned c=0;c<32;c++){
   unsigned dof=tile%2*32+c,at2=at+c/16*256+c%16;
   for(unsigned side=0;side<2;side++){out[(15+side)*1024+at2]=dof<54&&((masks[ids[side]][dof/32]>>(dof%32))&1u)?0x3f800000u:0u;}
   out[21*1024+at2]=0;
  }
 }
 cb_push_back(0,22);
}
cb_push_back(30,8);cb_pop_front(30,8);
}
