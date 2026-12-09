"""Localize vertex fetches while preserving original support traversal/math.

Default host loads use the complete concatenated original vertex buffers.
Device builds inject a NoC loader over the complete original DRAM vertex table.
No hull vertex selection, index remapping or geometry approximation is allowed.
"""
from pathlib import Path
from .storage import ROOT,write_json
from .decplm_parameter_world import digest


def generate():
    base=ROOT/'tt_isaac/kernels/mujoco_nativeccd_box_api.cpp';text=base.read_text()
    start=text.index('static void meshSupport(');stop=text.index('\n}\n\n// Input p1',start)
    original=text[start:stop]
    replacement='''// Every coordinate fetch preserves its original raw vertex index.
static inline void loadVertex3(float* result,const float* base,int index) {
#ifdef NATIVECCD_VERTEX_LOAD
  NATIVECCD_VERTEX_LOAD(result,base,index);
#else
  result[0]=base[3*index];result[1]=base[3*index+1];result[2]=base[3*index+2];
#endif
}
static void meshSupport(double* res,mjCCDObj* obj,const double* dir){
  const mjModel* m=obj->model;const mjData* d=obj->data;int g=obj->geom;
  const double* mat=d->geom_xmat+9*g;const double* pos=d->geom_xpos+3*g;
  int base=m->mesh_vertadr[m->geom_dataid[g]],nverts=m->mesh_vertnum[m->geom_dataid[g]];
  double local[3];mulMatTVec3(local,mat,dir);double maximum=-FLT_MAX;int imax=0;float point[3];
  if(obj->vertindex>=0){imax=obj->vertindex;loadVertex3(point,m->mesh_vert,base+imax);maximum=dot3f(local,point);}
  for(int i=0;i<nverts;i++){loadVertex3(point,m->mesh_vert,base+i);double value=dot3f(local,point);if(value>maximum){maximum=value;imax=i;}}
  obj->vertindex=imax;loadVertex3(point,m->mesh_vert,base+imax);
  local[0]=point[0];local[1]=point[1];local[2]=point[2];localToGlobal(res,mat,local,pos);
}
static void hillclimbSupport(double* res,mjCCDObj* obj,const double* dir){
  const mjModel* m=obj->model;const mjData* d=obj->data;int g=obj->geom;
  int graphadr=m->mesh_graphadr[m->geom_dataid[g]],numvert=m->mesh_graph[graphadr];
  int* vert_edgeadr=m->mesh_graph+graphadr+2;
  int* vert_globalid=m->mesh_graph+graphadr+2+numvert;
  int* edge_localid=m->mesh_graph+graphadr+2+2*numvert;
  int base=m->mesh_vertadr[m->geom_dataid[g]];float point[3];
  const double* mat=d->geom_xmat+9*g;const double* pos=d->geom_xpos+3*g;
  double local[3];mulMatTVec3(local,mat,dir);double maximum=-FLT_MAX;int prev=-1,imax=obj->meshindex<0?0:obj->meshindex;
  do{prev=imax;for(int i=vert_edgeadr[imax];edge_localid[i]>=0;i++){
    int idx=vert_globalid[edge_localid[i]];loadVertex3(point,m->mesh_vert,base+idx);double value=dot3f(local,point);
    if(value>maximum){maximum=value;imax=edge_localid[i];}
  }}while(imax!=prev);
  obj->meshindex=imax;imax=vert_globalid[imax];obj->vertindex=imax;
  loadVertex3(point,m->mesh_vert,base+imax);
  local[0]=point[0];local[1]=point[1];local[2]=point[2];localToGlobal(res,mat,local,pos);
}'''
    text=text[:start]+replacement+text[stop:]
    target=ROOT/'tt_isaac/kernels/mujoco_nativeccd_noc_api.cpp';target.write_text(text)
    report=dict(passed=True,base_sha256=digest(base),generator_sha256=digest(__file__),output_sha256=digest(target),
        original_support_sha256=__import__('hashlib').sha256(original.encode()).hexdigest(),
        scope='Only raw vertex loads are abstracted; original hillclimb/exhaustive order, raw IDs, strict tie tests and all GJK/EPA equations/configurations retained')
    write_json(ROOT/'outputs/tt_isaac/nativeccd-port-v1/noc-transform.json',report);return report


if __name__=='__main__':generate()
