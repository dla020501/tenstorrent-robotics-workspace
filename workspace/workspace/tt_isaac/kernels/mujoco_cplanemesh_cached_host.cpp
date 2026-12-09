// CPU emulator of the shared full-table raw vertex cache, never a device fallback.
#include "mujoco_nativeccd_vertex_cache.hpp"
namespace {
struct HostReader {
  const float* padded;
  void read(uint32_t global,float* out){for(int i=0;i<3;i++)out[i]=padded[8*global+i];}
};
using Context=nativeccd_vertex::Context<HostReader>;
inline void vertex_load(float* out,const float* opaque,int index){reinterpret_cast<Context*>(const_cast<float*>(opaque))->load(out,index);}
}
#define NATIVECCD_VERTEX_LOAD(out,base,index) vertex_load(out,base,index)
#include "mujoco_cplanemesh_api.cpp"
extern "C" void cplanemesh_cache_clear(void* memory){nativeccd_vertex::clear(reinterpret_cast<nativeccd_vertex::Entry*>(memory));}
extern "C" int cplanemesh_cached_contacts(const double* input,const int* descriptor,const float* padded,
    unsigned total,unsigned start,const int* graph,double* output,double* stats,void* workspace,void* cache) {
  HostReader reader{padded};Context context{&reader,reinterpret_cast<nativeccd_vertex::Entry*>(cache),{0,start},{0,unsigned(descriptor[3])},total};
  int result=cplanemesh_contacts(input,descriptor,reinterpret_cast<const float*>(&context),graph,output,stats,workspace);
  stats[7]=context.invalid;stats[8]=context.reads;stats[9]=context.hits;return context.invalid?-4:result;
}
