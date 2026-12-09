// Adapted from MuJoCo3.3.2 engine_collision_primitive.c:mjc_PlaneBox.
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
#include "mujoco_cbox_support.hpp"

extern "C" int cplane_contacts_workspace(const double* input,double* output,void*) {
    using namespace mujoco_cbox;
    const double* pos1=input; const double* mat1=input+3;
    const double* pos2=input+15; const double* mat2=input+18; const double* size2=input+27;
    const double margin=input[30];
    double norm[3]={mat1[2],mat1[5],mat1[8]};
    double dif[3]={pos2[0]-pos1[0],pos2[1]-pos1[1],pos2[2]-pos1[2]};
    double dist=mju_dot3(dif,norm);int count=0;
    for(int i=0;i<8;i++) {
        double vec[3]={i&1 ? size2[0] : -size2[0],i&2 ? size2[1] : -size2[1],i&4 ? size2[2] : -size2[2]};
        double corner[3];mju_mulMatVec3(corner,mat2,vec);
        double local_dist=mju_dot3(norm,corner);
        if(dist+local_dist>margin || local_dist>0)continue;
        double* contact=output+count*13;contact[0]=dist+local_dist;
        mju_copy3(contact+4,norm);mju_zero3(contact+7);
        mju_addToScl3(corner,pos2,1);
        mju_scl3(vec,norm,-contact[0]/2);
        mju_add3(contact+1,corner,vec);make_frame(contact+4);
        if(++count>=4)return 4;
    }
    return count;
}
