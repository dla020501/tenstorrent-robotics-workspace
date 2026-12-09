// Packed FP64 fixtures -> original C CCD using complete raw vertices in DRAM.
#pragma GCC optimize ("Os", "fp-contract=off")
#include "mujoco_nativeccd_noc_transport.hpp"
namespace {
constexpr auto source_args=TensorAccessorArgs<0>();
constexpr auto metadata_args=TensorAccessorArgs<source_args.next_compile_time_args_offset()>();
constexpr auto vertex_args=TensorAccessorArgs<metadata_args.next_compile_time_args_offset()>();
constexpr auto output_args=TensorAccessorArgs<vertex_args.next_compile_time_args_offset()>();
using VertexAccessor=decltype(TensorAccessor(vertex_args,uint32_t{}));
using Reader=NativeCCDNoCReader<VertexAccessor>;
using VertexContext=nativeccd_vertex::Context<Reader>;
inline void load_vertex(float* out,const float* opaque,int index) {
  reinterpret_cast<VertexContext*>(const_cast<float*>(opaque))->load(out,index);
}
}
#define NATIVECCD_VERTEX_LOAD(out,base,index) load_vertex(out,base,index)
#include "mujoco_nativeccd_noc_api.cpp"

void kernel_main() {
  const auto source=TensorAccessor(source_args,get_arg_val<uint32_t>(0));
  const auto metadata=TensorAccessor(metadata_args,get_arg_val<uint32_t>(1));
  const auto vertices=TensorAccessor(vertex_args,get_arg_val<uint32_t>(2));
  const auto destination=TensorAccessor(output_args,get_arg_val<uint32_t>(3));
  const uint32_t first=get_arg_val<uint32_t>(4),stride=get_arg_val<uint32_t>(5);
  const uint32_t cases=get_arg_val<uint32_t>(6),total=get_arg_val<uint32_t>(7);
  static_assert(sizeof(native_ccd::Workspace)<=114688,"CCD workspace overlaps cache");
  static_assert(114688+sizeof(nativeccd_vertex::Entry)*256<=122880,"Cache overlaps input");
  cb_reserve_back(0,64);const uint32_t base=get_write_ptr(0);
  auto* cache=reinterpret_cast<nativeccd_vertex::Entry*>(base+114688);
  nativeccd_vertex::clear(cache);
  auto* packed=reinterpret_cast<uint32_t*>(base+131072);
  auto* output=reinterpret_cast<double*>(base+196608);
  Reader reader{&vertices,base+124160};
  for(uint32_t i=first;i<cases;i+=stride) {
    noc_async_read_page(i,source,base+123392);noc_async_read_barrier();
    const auto* raw=reinterpret_cast<const uint32_t*>(base+123392);
    const uint32_t pair=raw[64];
    for(unsigned j=0;j<4;j++)noc_async_read_page(pair*4+j,metadata,base+131072+j*8192);
    noc_async_read_barrier();
    for(unsigned j=0;j<32;j++)output[j]=0;
    const auto* descriptor=reinterpret_cast<const int*>(packed+2);
    VertexContext context{&reader,cache,{packed[10],packed[11]},
      {uint32_t(descriptor[2]),uint32_t(descriptor[3])},total};
    int n=nativeccd_contacts(reinterpret_cast<const double*>(raw),descriptor,
      reinterpret_cast<const float*>(&context),reinterpret_cast<const int*>(packed+16),
      output+1,output+14,reinterpret_cast<void*>(base));
    output[0]=context.invalid?-4:n;
    output[21]=context.invalid;output[22]=context.reads;output[23]=context.hits;
    noc_async_write_page(i,destination,base+196608);noc_async_write_barrier();
  }
}
