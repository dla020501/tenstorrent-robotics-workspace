// CPU transport emulator; this file neither opens hardware nor executes NoC.
#include "mujoco_nativeccd_vertex_cache.hpp"
namespace {
struct HostReader {
  const float* padded;
  void read(uint32_t global,float* output) {
    for (int i=0;i<3;i++) output[i]=padded[8*global+i];
  }
};
using HostContext=nativeccd_vertex::Context<HostReader>;
inline void cached_vertex(float* out,const float* opaque,int index) {
  reinterpret_cast<HostContext*>(const_cast<float*>(opaque))->load(out,index);
}
}
#define NATIVECCD_VERTEX_LOAD(out,base,index) cached_vertex(out,base,index)
#include "mujoco_nativeccd_noc_api.cpp"

extern "C" unsigned nativeccd_cache_bytes() {
  return sizeof(nativeccd_vertex::Entry)*nativeccd_vertex::cache_entries;
}
extern "C" void nativeccd_cache_clear(void* memory) {
  nativeccd_vertex::clear(reinterpret_cast<nativeccd_vertex::Entry*>(memory));
}
extern "C" int nativeccd_cached_contacts(const double* input,const int* descriptor,
    const float* padded,unsigned total,const unsigned* starts,const int* graphs,
    double* output,double* stats,void* workspace,void* cache) {
  HostReader reader{padded};
  HostContext context{&reader,reinterpret_cast<nativeccd_vertex::Entry*>(cache),
    {starts[0],starts[1]},{unsigned(descriptor[2]),unsigned(descriptor[3])},total};
  int result=nativeccd_contacts(input,descriptor,reinterpret_cast<const float*>(&context),
    graphs,output,stats,workspace);
  stats[7]=context.invalid; stats[8]=context.reads; stats[9]=context.hits;
  return context.invalid?-4:result;
}
