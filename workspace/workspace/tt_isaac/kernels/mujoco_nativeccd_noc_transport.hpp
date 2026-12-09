// One original FP32 vertex per32-byte DRAM page; no vertex remapping.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "mujoco_nativeccd_vertex_cache.hpp"

template<class Accessor> struct NativeCCDNoCReader {
  const Accessor* accessor;
  uint32_t scratch;
  void read(uint32_t global,float* output) {
    noc_async_read_page(global,*accessor,scratch);
    noc_async_read_barrier();
    const auto* value=reinterpret_cast<const volatile float*>(scratch);
    for(unsigned i=0;i<3;i++)output[i]=value[i];
  }
};
