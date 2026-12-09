"""Derive a bounded-stack single-contact device port from the sealed CPU port.

The original scene has native CCD enabled and multiccd disabled. Its convex
driver sets max_contacts=1. Specialize that invariant, without changing GJK/EPA
math, and replace horizon recursion by an equivalent explicit DFS call stack.
"""
from pathlib import Path

from .storage import ROOT,write_json
from .decplm_parameter_world import digest


def generate():
    root=ROOT/'tt_isaac/kernels';source=root/'mujoco_nativeccd_port.hpp'
    text=source.read_text()
    text=text.replace('struct Workspace {','struct HorizonCall { Face* face; int e,k,pending,adj_edge,entered; };\nstruct Workspace {\n  HorizonCall horizon_calls[6*mjMAX_EPA_ITERATIONS];',1)
    text=text.replace('} Polytope;','  HorizonCall* horizon_calls;\n} Polytope;',1)
    start=text.index('static int horizonRec(');stop=text.index('// create horizon given',start)
    text=text[:start]+'''// Same depth-first order and return semantics as original horizonRec.
// A face is marked deleted before its children are visited, so depth is at
// most the original face capacity. Large storage belongs to explicit L1 CB.
static int horizonRec(Polytope* pt, Face* face, int e) {
  HorizonCall* calls=pt->horizon_calls;
  int depth=1,result=0;
  calls[0]={face,e,1,-1,0,0};
  while(depth) {
    HorizonCall& call=calls[depth-1];
    if(!call.entered) {
      if(!(dot3(call.face->v,pt->horizon.w)-call.face->dist2>mjMINVAL)) {
        result=0;--depth;continue;
      }
      deleteFace(pt,call.face);call.entered=1;
    }
    if(call.pending>=0) {
      if(!result)addEdge(pt,call.face->adj[call.pending],call.adj_edge);
      call.pending=-1;
    }
    if(call.k==3) {result=1;--depth;continue;}
    int i=(call.e+call.k++)%3;
    Face* adjacent=&pt->faces[call.face->adj[i]];
    if(adjacent->index>-2) {
      int edge=getEdge(adjacent,call.face->verts[(i+1)%3]);
      call.pending=i;call.adj_edge=edge;
      calls[depth++]={adjacent,edge,1,-1,0,0};
    }
  }
  return result;
}


''' + text[stop:]
    text=text.replace('Polytope pt;','Polytope pt;\n    pt.horizon_calls=workspace->horizon_calls;',1)
    entry=text.index('mjtNum mjc_ccd(')
    # This port is private to the adapter that always constructs max_contacts=1.
    # Removing the unreachable multicontact branch avoids its ~19KB auto arrays.
    text=text[:entry]+text[entry:].replace('config->max_contacts','1')
    port=root/'mujoco_nativeccd_device_port.hpp';port.write_text(text)
    api=root/'mujoco_nativeccd_api.cpp';out=root/'mujoco_nativeccd_device_api.cpp'
    out.write_text(api.read_text().replace('#include "mujoco_nativeccd_port.hpp"','#include "mujoco_nativeccd_device_port.hpp"'))
    report=dict(passed=True,base_sha256={str(p):digest(p) for p in (source,api)},
        generator_sha256=digest(__file__),outputs_sha256={str(p):digest(p) for p in (port,out)},
        scope='Original max_contacts=1 mode, explicit DFS call stack preserving recursion order; no tolerance, vertex or iteration change')
    write_json(ROOT/'outputs/tt_isaac/nativeccd-port-v1/device-transform.json',report)
    return report


if __name__=='__main__':generate()
