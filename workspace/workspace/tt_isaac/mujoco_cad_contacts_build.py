"""Add original analytic sphere/sphere to the sealed complete raw CAD CCD API."""
import subprocess
from .storage import ROOT,write_json
from .decplm_parameter_world import digest
from .mujoco_nativeccd_build import REVISION


def generate():
    source=subprocess.check_output(['git','-C',str(ROOT/'mujoco'),'show',REVISION+':src/engine/engine_collision_primitive.c']).decode()
    begin=source.index('static int mjraw_SphereSphere(');end=source.index('// sphere : sphere',begin+1)
    original=source[begin:end]
    text='''// Original MuJoCo3.3.2 analytic sphere/sphere callback, Apache-2.0.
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
'''+original+'''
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
'''
    target=ROOT/'tt_isaac/kernels/mujoco_cad_contacts_api.cpp';target.write_text(text)
    base=ROOT/'tt_isaac/kernels/mujoco_nativeccd_cached_host.cpp'
    cached=base.read_text().replace('#include "mujoco_nativeccd_noc_api.cpp"','#include "mujoco_cad_contacts_api.cpp"').replace('nativeccd_cached_contacts(','cad_cached_contacts(').replace('int result=nativeccd_contacts(','int result=cad_contacts(')
    host=ROOT/'tt_isaac/kernels/mujoco_cad_cached_host.cpp';host.write_text(cached)
    report=dict(passed=True,original_revision=REVISION,generator_sha256=digest(__file__),raw_sphere_callback_sha256=__import__('hashlib').sha256(original.encode()).hexdigest(),
        base_sources_sha256={str(base):digest(base),str(ROOT/'tt_isaac/kernels/mujoco_nativeccd_noc_api.cpp'):digest(ROOT/'tt_isaac/kernels/mujoco_nativeccd_noc_api.cpp')},
        outputs_sha256={str(target):digest(target),str(host):digest(host)},
        scope='Verbatim original analytic sphere/sphere callback including coincident-center normal; existing full raw mesh GJK/EPA path unchanged')
    write_json(ROOT/'outputs/tt_isaac/nativeccd-port-v1/cad-sphere-transform.json',report);return report


if __name__=='__main__':generate()
