// Original MuJoCo3.3.2 analytic sphere/sphere callback, Apache-2.0.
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
namespace mujoco_sphere_contact {
using namespace mujoco_cbox;
inline double mju_sqrt(double x){return sqrt(x);}
inline void mju_addTo3(double* a,const double* b){for(int i=0;i<3;i++)a[i]+=b[i];}
inline void mju_cross(double* a,const double* b,const double* c){
 a[0]=b[1]*c[2]-b[2]*c[1];a[1]=b[2]*c[0]-b[0]*c[2];a[2]=b[0]*c[1]-b[1]*c[0];
}
static int mjraw_SphereSphere(mjContact* con, mjtNum margin,
                              const mjtNum* pos1, const mjtNum* mat1, const mjtNum* size1,
                              const mjtNum* pos2, const mjtNum* mat2, const mjtNum* size2) {
  // check bounding spheres (this is called from other functions)
  mjtNum dif[3] = {pos1[0] - pos2[0], pos1[1] - pos2[1], pos1[2] - pos2[2]};
  mjtNum cdist_sqr = mju_dot3(dif, dif);
  mjtNum min_dist = margin + size1[0] + size2[0];
  if (cdist_sqr > min_dist*min_dist) {
    return 0;
  }

  // depth and normal
  con[0].dist = mju_sqrt(cdist_sqr) - size1[0] - size2[0];
  mju_sub3(con[0].frame, pos2, pos1);
  mjtNum len = mju_normalize3(con[0].frame);

  // if centers are the same, norm = cross-product of z axes
  //  if z axes are parallel, norm = [1;0;0]
  if (len < mjMINVAL) {
    mjtNum axis1[3] = {mat1[2], mat1[5], mat1[8]};
    mjtNum axis2[3] = {mat2[2], mat2[5], mat2[8]};
    mju_cross(con[0].frame, axis1, axis2);
    mju_normalize3(con[0].frame);
  }

  // position
  mju_scl3(con[0].pos, con[0].frame, size1[0] + con[0].dist/2);
  mju_addTo3(con[0].pos, pos1);

  mju_zero3(con[0].frame+3);
  return 1;
}




}
extern "C" int cad_contacts(const double* input,const int* descriptor,const float* vertices,const int* graphs,
    double* output,double* stats,void* memory) {
 if(descriptor[0]!=2 || descriptor[1]!=2)return nativeccd_contacts(input,descriptor,vertices,graphs,output,stats,memory);
 for(int i=0;i<8;i++)stats[i]=0;
 if(input[30]!=0 || descriptor[2] || descriptor[3] || descriptor[4] || descriptor[5])return -1;
 mujoco_cbox::mjContact contact{};
 int n=mujoco_sphere_contact::mjraw_SphereSphere(&contact,input[30],input,input+3,input+12,input+15,input+18,input+27);
 stats[4]=n;stats[6]=nativeccd_workspace_bytes();
 if(n){output[0]=contact.dist;for(int i=0;i<3;i++)output[1+i]=contact.pos[i];for(int i=0;i<9;i++)output[4+i]=contact.frame[i];mujoco_cbox::make_frame(output+4);}
 return n;
}
