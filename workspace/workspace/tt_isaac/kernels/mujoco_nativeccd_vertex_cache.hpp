// Raw vertex addressing shared by host transport tests and the future NoC reader.
// The complete original vertex table remains external to this small cache.
#pragma once
#include <stdint.h>

namespace nativeccd_vertex {
constexpr unsigned cache_entries = 256;
struct Entry { uint32_t key; float xyz[3]; };
static_assert(sizeof(Entry) * cache_entries == 4096, "Fixed 4KiB vertex cache");

inline void clear(Entry* entries) {
  for (unsigned i=0; i<cache_entries; ++i) entries[i].key=UINT32_MAX;
}

template<class Reader> struct Context {
  Reader* reader;
  Entry* cache;
  uint32_t start[2], count[2], total;
  uint32_t reads=0, hits=0;
  bool invalid=false;

  void load(float* output, int index) {
    if (index<0 || uint32_t(index)>=count[0]+count[1]) {
      invalid=true; output[0]=output[1]=output[2]=0; return;
    }
    const uint32_t local=uint32_t(index);
    const uint32_t global=local<count[0]?start[0]+local:start[1]+local-count[0];
    if (global>=total) {
      invalid=true; output[0]=output[1]=output[2]=0; return;
    }
    Entry& entry=cache[global & (cache_entries-1)];
    if (entry.key!=global) {
      reader->read(global,entry.xyz); entry.key=global; ++reads;
    } else { ++hits; }
    output[0]=entry.xyz[0]; output[1]=entry.xyz[1]; output[2]=entry.xyz[2];
  }
};
}
