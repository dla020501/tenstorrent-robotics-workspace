// Derived from MuJoCo3.3.2 engine_collision_convex.c:
// mjccd_support mesh branch, addplanemesh and mjc_PlaneConvex.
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
#include "mujoco_nativeccd_noc_api.cpp"

namespace native_ccd {
// PlaneConvex calls libccd support, whose initial vertex/tie traversal differs
// from native GJK's hillclimbSupport. Preserve that original search exactly.
static void planeMeshSupport(double* result,mjCCDObj* obj,const double* direction) {
  const auto* m=obj->model;const auto* d=obj->data;int g=obj->geom;
  const int mesh=m->geom_dataid[g],base=m->mesh_vertadr[mesh];
  double local[3];mujoco_cbox::mju_mulMatTVec3(local,d->geom_xmat+9*g,direction);
  double maximum=-1E+10;int best=-1;float point[3];
  if(m->mesh_graphadr[mesh]<0) {
    for(int i=0;i<m->mesh_vertnum[mesh];i++) {
      loadVertex3(point,m->mesh_vert,base+i);double value=dot3f(local,point);
      if(value>maximum){maximum=value;best=i;}
    }
    obj->meshindex=best;
  } else {
    int adr=m->mesh_graphadr[mesh],num=m->mesh_graph[adr];
    const int* edgeadr=m->mesh_graph+adr+2;
    const int* global=m->mesh_graph+adr+2+num;
    const int* edges=m->mesh_graph+adr+2+2*num;
    best=obj->meshindex<0?0:obj->meshindex;
    loadVertex3(point,m->mesh_vert,base+global[best]);maximum=dot3f(local,point);
    int change=1;
    while(change) {
      change=0;int i=edgeadr[best],localid;
      while((localid=edges[i])>=0) {
        loadVertex3(point,m->mesh_vert,base+global[localid]);double value=dot3f(local,point);
        if(value>maximum){maximum=value;best=localid;change=1;}
        ++i;
      }
    }
    obj->meshindex=best;best=global[best];
  }
  if(best<0){++*obj->warnings;mujoco_cbox::mju_zero3(result);}
  else {loadVertex3(point,m->mesh_vert,base+best);for(int i=0;i<3;i++)result[i]=double(point[i]);}
  // libccd adds the zero margin term before its matrix/translation operations.
  for(int i=0;i<3;i++)result[i]+=local[i]*obj->margin/2;
  mujoco_cbox::mju_mulMatVec3(result,d->geom_xmat+9*g,result);
  mujoco_cbox::mju_addToScl3(result,d->geom_xpos+3*g,1.);
}

static int planeMeshExtra(double* contact,const float* vertex,const double* plane,
    const double* normal,const double* position,const double* rotation,const double* first,double rbound) {
  double point[3],v[3]={double(vertex[0]),double(vertex[1]),double(vertex[2])};
  mujoco_cbox::mju_mulMatVec3(point,rotation,v);mujoco_cbox::mju_addToScl3(point,position,1.);
  double separation[3];mujoco_cbox::mju_sub3(separation,point,first);
  if(sqrt(mujoco_cbox::mju_dot3(separation,separation))<.3*rbound)return 0;
  double difference[3];mujoco_cbox::mju_sub3(difference,point,plane);
  contact[0]=mujoco_cbox::mju_dot3(normal,difference);
  mujoco_cbox::mju_copy3(contact+1,point);mujoco_cbox::mju_addToScl3(contact+1,normal,-.5*contact[0]);
  mujoco_cbox::mju_copy3(contact+4,normal);mujoco_cbox::mju_zero3(contact+7);return 1;
}
}

// Original two-object input plus the original F64 mesh bounding radius at32.
// Output holds all3original plane/mesh contacts; original slot capacity is4.
extern "C" int cplanemesh_contacts(const double* input,const int* descriptor,
    const float* vertices,const int* graphs,double* output,double* stats,void* memory) {
  using namespace native_ccd;auto& w=*reinterpret_cast<Workspace*>(memory);
  for(int i=0;i<8;i++)stats[i]=0;
  if(descriptor[0]!=0 || descriptor[1]!=7 || descriptor[2]!=0 || descriptor[3]<=0 || descriptor[4]!=0 || input[30]!=0 || input[32]<=0)return -1;
  w.model={};w.data={};w.warnings=0;
  for(int i=0;i<2;i++) {
    for(int j=0;j<3;j++){w.position[i*3+j]=input[i*15+j];w.sizes[i*3+j]=input[i*15+12+j];}
    for(int j=0;j<9;j++)w.rotation[i*9+j]=input[i*15+3+j];
    w.dataid[i]=i;w.vertnum[i]=descriptor[2+i];w.vertadr[i]=0;w.graphadr[i]=i && descriptor[5]>0?0:-1;
  }
  w.data.geom_xpos=w.position;w.data.geom_xmat=w.rotation;
  w.model.geom_dataid=w.dataid;w.model.geom_size=w.sizes;w.model.mesh_vert=const_cast<float*>(vertices);
  w.model.mesh_vertadr=w.vertadr;w.model.mesh_vertnum=w.vertnum;w.model.mesh_graphadr=w.graphadr;w.model.mesh_graph=const_cast<int*>(graphs);
  auto& obj=w.objects[1];obj={};obj.model=&w.model;obj.data=&w.data;obj.geom=1;obj.geom_type=7;obj.meshindex=obj.vertindex=-1;obj.warnings=&w.warnings;
  const double* plane=w.position;const double* position=w.position+3;const double* rotation=w.rotation+9;
  double normal[3]={w.rotation[2],w.rotation[5],w.rotation[8]},direction[3]={-normal[0],-normal[1],-normal[2]},support[3],difference[3];
  planeMeshSupport(support,&obj,direction);mujoco_cbox::mju_sub3(difference,support,plane);
  double distance=mujoco_cbox::mju_dot3(normal,difference);stats[6]=sizeof(Workspace);
  if(distance>input[30])return 0;
  output[0]=distance;mujoco_cbox::mju_copy3(output+1,support);mujoco_cbox::mju_addToScl3(output+1,normal,-.5*distance);
  mujoco_cbox::mju_copy3(output+4,normal);mujoco_cbox::mju_zero3(output+7);
  double local[3];mujoco_cbox::mju_mulMatTVec3(local,rotation,direction);
  mujoco_cbox::mju_sub3(difference,position,plane);double threshold=mujoco_cbox::mju_dot3(normal,difference)-input[30];
  int count=1;float point[3];
  if(w.graphadr[1]<0) {
    for(int i=0;i<w.vertnum[1] && count<3;i++) {
      loadVertex3(point,vertices,i);double value=dot3f(local,point);
      if(value>threshold && i!=obj.meshindex)count+=planeMeshExtra(output+count*13,point,plane,normal,position,rotation,output+1,input[32]);
    }
  } else if(obj.meshindex>=0) {
    int num=graphs[0];const int* edgeadr=graphs+2;const int* global=graphs+2+num;const int* edges=graphs+2+2*num;
    int i=edgeadr[obj.meshindex],localid;
    while((localid=edges[i])>=0 && count<3) {
      loadVertex3(point,vertices,global[localid]);double value=dot3f(local,point);
      if(value>threshold)count+=planeMeshExtra(output+count*13,point,plane,normal,position,rotation,output+1,input[32]);
      ++i;
    }
  }
  for(int i=0;i<count;i++)mujoco_cbox::make_frame(output+13*i+4);
  stats[3]=w.warnings;stats[4]=count;return count;
}
