#include "mujoco_cbox_workspace.hpp"

// The exported flat ABI is also used for offline device-code compilation.
extern "C" int cbox_contacts_workspace(const mujoco_cbox::mjtNum* input,mujoco_cbox::mjtNum* output,mujoco_cbox::Workspace* workspace) {
    using namespace mujoco_cbox;
    auto& model=workspace->model;auto& data=workspace->data;auto& contacts=workspace->contacts;
    // Input: p1(3),R1(9),size1(3),p2(3),R2(9),size2(3),margin(1).
    mju_copy3(data.geom_xpos,input);mju_copy(data.geom_xmat,input+3,9);mju_copy3(model.geom_size,input+12);
    mju_copy3(data.geom_xpos+3,input+15);mju_copy(data.geom_xmat+9,input+18,9);mju_copy3(model.geom_size+3,input+27);
    mjtNum margin=input[30];int n=raw_box_box_workspace(&model,&data,contacts,0,1,margin,workspace->raw);
    if(n<0 || n>mjMAXCONPAIR)return -1;
    mjtNum size1[3],size2[3];
    for(int i=0;i<3;i++){size1[i]=model.geom_size[i]+margin;size2[i]=model.geom_size[3+i]+margin;}
    // Original collision-driver outside filter and LAST-duplicate retention.
    for(int i=0;i<n;i++){
        int a=outside(contacts[i].pos,data.geom_xpos,data.geom_xmat,size1,1.01);
        int b=outside(contacts[i].pos,data.geom_xpos+3,data.geom_xmat+9,size2,1.01);
        contacts[i].dim=((a==1 && b!=-1)||(b==1 && a!=-1))?-1:0;
    }
    for(int i=0;i<n-1;i++)if(contacts[i].dim!=-1){
        for(int j=i+1;j<n;j++)if(contacts[j].dim!=-1){
            bool same=true;for(int k=0;k<3;k++)same=same && contacts[i].pos[k]==contacts[j].pos[k];
            if(same){contacts[i].dim=-1;break;}
        }
    }
    int count=0;
    for(int i=0;i<n;i++)if(contacts[i].dim==0){
        make_frame(contacts[i].frame);
        output[count*13]=contacts[i].dist;
        mju_copy3(output+count*13+1,contacts[i].pos);mju_copy(output+count*13+4,contacts[i].frame,9);count++;
    }
    return count;
}

extern "C" unsigned cbox_workspace_bytes() {return sizeof(mujoco_cbox::Workspace);}
