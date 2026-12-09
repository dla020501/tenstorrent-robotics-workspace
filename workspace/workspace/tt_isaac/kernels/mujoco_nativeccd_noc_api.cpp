// Support callbacks adapted verbatim from MuJoCo3.3.2 engine_collision_convex.c.
// Copyright 2021 DeepMind Technologies Limited
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// https://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "mujoco_nativeccd_device_port.hpp"

namespace native_ccd {
static inline void mulMatTVec3(double* res,const double* mat,const double* dir){
  res[0]=mat[0]*dir[0]+mat[3]*dir[1]+mat[6]*dir[2];
  res[1]=mat[1]*dir[0]+mat[4]*dir[1]+mat[7]*dir[2];
  res[2]=mat[2]*dir[0]+mat[5]*dir[1]+mat[8]*dir[2];
}
static inline void localToGlobal(double* res,const double* mat,const double* dir,const double* pos){
  res[0]=mat[0]*dir[0]+mat[1]*dir[1]+mat[2]*dir[2];
  res[1]=mat[3]*dir[0]+mat[4]*dir[1]+mat[5]*dir[2];
  res[2]=mat[6]*dir[0]+mat[7]*dir[1]+mat[8]*dir[2];
  res[0]+=pos[0];res[1]+=pos[1];res[2]+=pos[2];
}
static inline double dot3f(const double* a,const float* b){return a[0]*(double)b[0]+a[1]*(double)b[1]+a[2]*(double)b[2];}
static void center(double* res,const mjCCDObj* obj){mujoco_cbox::mju_copy3(res,obj->data->geom_xpos+3*obj->geom);}
void mjc_pointSupport(double* res,mjCCDObj* obj,const double*){center(res,obj);}
void mjc_lineSupport(double* res,mjCCDObj* obj,const double* dir){
  int i=3*obj->geom;const double* mat=obj->data->geom_xmat+3*i;const double* pos=obj->data->geom_xpos+i;
  double local[3],tmp[3];mulMatTVec3(local,mat,dir);tmp[0]=tmp[1]=0;
  tmp[2]=local[2]>=0?obj->model->geom_size[i+1]:-obj->model->geom_size[i+1];localToGlobal(res,mat,tmp,pos);
}
static void sphereSupport(double* res,mjCCDObj* obj,const double* dir){
  const double* pos=obj->data->geom_xpos+3*obj->geom;double radius=obj->model->geom_size[3*obj->geom];
  res[0]=radius*dir[0]+pos[0];res[1]=radius*dir[1]+pos[1];res[2]=radius*dir[2]+pos[2];
}
static void mjc_boxSupport(mjtNum res[3], mjCCDObj* obj, const mjtNum dir[3]) {
  const mjModel* m = obj->model;
  const mjData* d = obj->data;

  // box data
  int i = 3*obj->geom;
  const mjtNum* mat = d->geom_xmat + 3*i;
  const mjtNum* pos = d->geom_xpos + i;
  const mjtNum* size = m->geom_size + i;

  // rotate dir to geom local frame
  mjtNum local_dir[3], tmp[3];
  mulMatTVec3(local_dir, mat, dir);

  // find support point in local frame
  tmp[0] = (local_dir[0] >= 0 ? 1 : -1) * size[0];
  tmp[1] = (local_dir[1] >= 0 ? 1 : -1) * size[1];
  tmp[2] = (local_dir[2] >= 0 ? 1 : -1) * size[2];

  // mark the index of the corner of the box for fast lookup
  obj->vertindex = 0;
  if (tmp[0] > 0) obj->vertindex |= 1;
  if (tmp[1] > 0) obj->vertindex |= 2;
  if (tmp[2] > 0) obj->vertindex |= 4;

  // transform support point to global frame
  localToGlobal(res, mat, tmp, pos);
}




// Every coordinate fetch preserves its original raw vertex index.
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
}
}

// Input p1,R1,size1,p2,R2,size2,margin,tolerance. Descriptor types, vertex counts,
// raw graph lengths, iteration limit. All geometry buffers are original data.
extern "C" int nativeccd_contacts(const double* input,const int* descriptor,const float* vertices,const int* graphs,
                                  double* output,double* stats,void* memory){
  using namespace native_ccd;auto& w=*reinterpret_cast<Workspace*>(memory);
  for(int i=0;i<8;i++)stats[i]=0;
  if(input[30]!=0 || input[31]<=0 || descriptor[6]<1 || descriptor[6]>mjMAX_EPA_ITERATIONS)return -1;
  for(int i=0;i<2;i++)if(descriptor[i]!=mjGEOM_SPHERE && descriptor[i]!=mjGEOM_MESH && descriptor[i]!=mjGEOM_BOX)return -2;
  w.model={};w.data={};w.warnings=0;
  for(int i=0;i<2;i++){
    for(int j=0;j<3;j++){w.position[i*3+j]=input[i*15+j];w.sizes[i*3+j]=input[i*15+12+j];}
    for(int j=0;j<9;j++)w.rotation[i*9+j]=input[i*15+3+j];
    w.dataid[i]=i;w.vertnum[i]=descriptor[2+i];w.vertadr[i]=i?descriptor[2]:0;
    w.graphadr[i]=descriptor[4+i]>0?(i?descriptor[4]:0):-1;
  }
  w.data.geom_xpos=w.position;w.data.geom_xmat=w.rotation;
  w.model.geom_dataid=w.dataid;w.model.geom_size=w.sizes;
  w.model.mesh_vert=const_cast<float*>(vertices);w.model.mesh_vertadr=w.vertadr;w.model.mesh_vertnum=w.vertnum;
  w.model.mesh_graph=const_cast<int*>(graphs);w.model.mesh_graphadr=w.graphadr;
  for(int i=0;i<2;i++){
    auto& obj=w.objects[i];obj={};obj.model=&w.model;obj.data=&w.data;obj.geom=i;obj.geom_type=descriptor[i];
    obj.vertindex=obj.meshindex=obj.flex=obj.elem=obj.vert=-1;obj.rotate[0]=1;obj.center=center;obj.warnings=&w.warnings;
    obj.support=obj.geom_type==mjGEOM_SPHERE?sphereSupport:obj.geom_type==mjGEOM_BOX?mjc_boxSupport:(w.graphadr[i]>=0 && w.vertnum[i]>=10?hillclimbSupport:meshSupport);
  }
  mjCCDConfig config{descriptor[6],input[31],1,0,nullptr,nullptr,nullptr};
  double distance=mjc_ccd(&config,&w.status,w.objects,w.objects+1,&w);
  stats[0]=w.status.gjk_iterations;stats[1]=w.status.epa_iterations;stats[2]=w.status.epa_status;
  stats[3]=w.warnings;stats[4]=w.status.nx;stats[5]=distance;stats[6]=sizeof(Workspace);
  if(distance>=0)return 0;
  if(w.status.nx!=1)return -3;
  output[0]=distance;
  for(int i=0;i<3;i++){output[1+i]=.5*(w.status.x1[i]+w.status.x2[i]);output[4+i]=w.status.x1[i]-w.status.x2[i];}
  for(int i=3;i<9;i++)output[4+i]=0;
  mujoco_cbox::make_frame(output+4);return 1;
}
extern "C" unsigned nativeccd_workspace_bytes(){return sizeof(native_ccd::Workspace);}
