// Native full-scene FP32 geometry -> raw DRAM vertex CCD -> FP32 solver arrays.
#pragma GCC optimize ("Os", "fp-contract=off")
#include "mujoco_nativeccd_noc_transport.hpp"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();
constexpr auto a7=TensorAccessorArgs<a6.next_compile_time_args_offset()>();
using VertexAccessor=decltype(TensorAccessor(a3,uint32_t{}));
using Reader=NativeCCDNoCReader<VertexAccessor>;
using VertexContext=nativeccd_vertex::Context<Reader>;
inline void load_vertex(float* out,const float* opaque,int index) {
  reinterpret_cast<VertexContext*>(const_cast<float*>(opaque))->load(out,index);
}
}
#define NATIVECCD_VERTEX_LOAD(out,base,index) load_vertex(out,base,index)
#include "mujoco_cplanemesh_api.cpp"

void kernel_main() {
  const unsigned batch=get_arg_val<uint32_t>(14);
  const auto position=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto rotation=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const auto metadata=TensorAccessor(a2,get_arg_val<uint32_t>(2));
  const auto vertices=TensorAccessor(a3,get_arg_val<uint32_t>(3));
  const auto distances=TensorAccessor(a4,get_arg_val<uint32_t>(4));
  const auto points=TensorAccessor(a5,get_arg_val<uint32_t>(5));
  const auto frames=TensorAccessor(a6,get_arg_val<uint32_t>(6));
  const auto counts=TensorAccessor(a7,get_arg_val<uint32_t>(7));
 constexpr auto pair_accessor=TensorAccessorArgs<a7.next_compile_time_args_offset()>();
 const auto pair_flags=TensorAccessor(pair_accessor,get_arg_val<uint32_t>(8));
 const unsigned pair_start=get_arg_val<uint32_t>(15);
 const unsigned canonical_slots=get_arg_val<uint32_t>(16);
 const unsigned width_d=get_arg_val<uint32_t>(17);
 const unsigned width_p=get_arg_val<uint32_t>(18);
 const unsigned width_f=get_arg_val<uint32_t>(19);
 const unsigned width_c=get_arg_val<uint32_t>(20);

  const uint32_t first=get_arg_val<uint32_t>(9),stride=get_arg_val<uint32_t>(10);
  const uint32_t pairs=get_arg_val<uint32_t>(11),slots=get_arg_val<uint32_t>(12),total=get_arg_val<uint32_t>(13);
  static_assert(sizeof(native_ccd::Workspace)<=114688,"CCD workspace overlaps cache");
  static_assert(114688+sizeof(nativeccd_vertex::Entry)*256<=122880,"Cache overlaps input");
  cb_reserve_back(0,64);const uint32_t base=get_write_ptr(0);
 cb_reserve_back(31,1);const unsigned flags_base=get_write_ptr(31);unsigned cached_tag=0xffffffffu;

  auto* cache=reinterpret_cast<nativeccd_vertex::Entry*>(base+114688);nativeccd_vertex::clear(cache);
  auto* input=reinterpret_cast<double*>(base+122880);
  auto* packed=reinterpret_cast<uint32_t*>(base+131072);
  auto* contact=reinterpret_cast<double*>(base+196608);auto* stats=reinterpret_cast<double*>(base+196928);
  auto* dist=reinterpret_cast<volatile float*>(base+197120);
  auto* pos=reinterpret_cast<volatile float*>(base+197152);
  auto* frame=reinterpret_cast<volatile float*>(base+197216);
  auto* count=reinterpret_cast<volatile uint32_t*>(base+197376);
  Reader reader{&vertices,base+124160};
  for(uint32_t task=first;task<pairs*batch;task+=stride) {
    const uint32_t pair=task%pairs,env=task/pairs;
 const unsigned global_pair=pair_start+pair,tag=env*320+global_pair/8;
 if(tag!=cached_tag){noc_async_read(get_noc_addr(tag/32,pair_flags)+(tag%32)*32,flags_base+(tag%2)*32,32);noc_async_read_barrier();cached_tag=tag;}
 if(!reinterpret_cast<const volatile uint32_t*>(flags_base+(tag%2)*32)[global_pair%8]){
  for(unsigned i=0;i<width_d;i++)dist[i]=1.f;
  for(unsigned i=0;i<width_p;i++)pos[i]=0.f;
  for(unsigned i=0;i<width_f;i++)frame[i]=0.f;
  for(unsigned slot=0;slot<canonical_slots;slot++)for(unsigned i=0;i<9;i++)frame[slot*9+i]=(i%4==0)?1.f:0.f;
  for(unsigned i=0;i<width_c;i++)count[i]=0;
  noc_async_write_page(task,distances,reinterpret_cast<uint32_t>(dist));noc_async_write_page(task,points,reinterpret_cast<uint32_t>(pos));
  noc_async_write_page(task,frames,reinterpret_cast<uint32_t>(frame));noc_async_write_page(task,counts,reinterpret_cast<uint32_t>(count));noc_async_write_barrier();
  continue;
 }

    for(unsigned j=0;j<4;j++)noc_async_read_page(pair*4+j,metadata,base+131072+j*8192);
    noc_async_read_barrier();
    const auto* constants=reinterpret_cast<const double*>(packed+8174);
    for(unsigned body=0;body<2;body++) {
      uint32_t geom=packed[body],offset=body*15;
      noc_async_read_page(env*118+geom,position,base+123392);
      for(unsigned row=0;row<3;row++)noc_async_read_page(env*354+geom*3+row,rotation,base+123520+row*128);
      noc_async_read_barrier();
      const auto* x=reinterpret_cast<const volatile float*>(base+123392);
      for(unsigned j=0;j<3;j++)input[offset+j]=double(x[j]);
      for(unsigned row=0;row<3;row++) {
        const auto* r=reinterpret_cast<const volatile float*>(base+123520+row*128);
        for(unsigned col=0;col<3;col++)input[offset+3+row*3+col]=double(r[col]);
      }
      for(unsigned j=0;j<3;j++)input[offset+12+j]=constants[body*3+j];
    }
    input[30]=constants[6];input[31]=constants[7];input[32]=constants[8];
    const auto* descriptor=reinterpret_cast<const int*>(packed+2);
    VertexContext context{&reader,cache,{packed[10],packed[11]},
      {uint32_t(descriptor[2]),uint32_t(descriptor[3])},total};
    int n=cplanemesh_contacts(input,descriptor,reinterpret_cast<const float*>(&context),
      reinterpret_cast<const int*>(packed+16),contact,stats,reinterpret_cast<void*>(base));
    if(context.invalid)n=-4;
    for(unsigned j=0;j<8;j++)dist[j]=1.f;
    for(unsigned j=0;j<16;j++)pos[j]=0.f;
    for(unsigned j=0;j<40;j++)frame[j]=0.f;
    for(unsigned j=0;j<slots;j++)for(unsigned k=0;k<9;k++)frame[j*9+k]=(k%4==0)?1.f:0.f;
    for(unsigned j=0;j<16;j++)count[j]=0;
    count[0]=n;count[1]=uint32_t(stats[3]);count[2]=sizeof(native_ccd::Workspace);
    count[3]=uint32_t(stats[0]);count[4]=uint32_t(stats[1]);count[5]=uint32_t(stats[2]);count[6]=uint32_t(stats[4]);
    count[7]=context.reads;count[8]=context.hits;count[9]=context.invalid;
    if(n>0 && n<=3) for(int k=0;k<n;k++) {
      dist[k]=float(contact[13*k]);
      for(unsigned j=0;j<3;j++)pos[3*k+j]=float(contact[13*k+1+j]);
      for(unsigned j=0;j<9;j++)frame[9*k+j]=float(contact[13*k+4+j]);
    }
    noc_async_write_page(task,distances,base+197120);noc_async_write_page(task,points,base+197152);
    noc_async_write_page(task,frames,base+197216);noc_async_write_page(task,counts,base+197376);
    noc_async_write_barrier();
  }
 cb_push_back(31,1);cb_pop_front(31,1);
}
