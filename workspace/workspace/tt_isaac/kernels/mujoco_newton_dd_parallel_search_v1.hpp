#pragma once
#include "mujoco_newton_dd_search_affine_v1.hpp"
namespace mujoco_newton_dd_parallel_search {
using namespace mujoco_newton_dd_search;
inline bool inactive_contact_row(unsigned r,const float* weight){
 if(r<36)return false;
 const unsigned first=36+3*((r-36)/3);
 return weight[first]==0.f&&weight[first+1]==0.f&&weight[first+2]==0.f;
}
inline Number active_change(Number alpha,Number linear,Number quadratic,const Number* jacdir,const float* weight,const Number* cache,const Number* value,Number* scratch){
 Number result=alpha*linear+.5*alpha*alpha*quadratic;
 Number* delta=scratch+64;for(unsigned r=0;r<36;r++)delta[r]=alpha*jacdir[r];
 for(unsigned r=0;r<36;r++){const Number old=minimum(value[r],0.),next=minimum(value[r]+delta[r],0.),d=(value[r]<0.&&value[r]+delta[r]<0.)?delta[r]:next-old;result+=.5*Number(weight[r])*d*(2.*old+d);}
 for(unsigned c=0;c<64;c++){
  const unsigned row=36+3*c;if(weight[row]==0.f&&weight[row+1]==0.f&&weight[row+2]==0.f)continue;for(unsigned i=0;i<3;i++)delta[row+i]=alpha*jacdir[row+i];const Number* cached=cache+c*16;const Number mu=cached[0],sc[3]={mu,cached[1],cached[2]};
  Number u[3],du[3],next[3];for(unsigned i=0;i<3;i++){u[i]=cached[3+i];du[i]=delta[row+i]*sc[i];next[i]=u[i]+du[i];}
  const Region old={cached[3],cached[6],cached[7]!=0.,cached[8]!=0.},after=region(next,mu);
  for(unsigned i=0;i<3;i++){const Number before=old.bottom?value[row+i]:0.,following=after.bottom?(value[row+i]+delta[row+i]):0.,d=(old.bottom&&after.bottom)?delta[row+i]:following-before;result+=.5*Number(weight[row+i])*d*(2.*before+d);}
  const Number denominator=old.t+after.t>0.?old.t+after.t:1.,dt=(du[1]*(2.*u[1]+du[1])+du[2]*(2.*u[2]+du[2]))/denominator;
  const Number before=old.middle?old.n-mu*old.t:0.,following=after.middle?after.n-mu*after.t:0.,d=(old.middle&&after.middle)?du[0]-mu*dt:following-before;
  const Number dm=cached[9];result+=.5*dm*d*(2.*before+d);
 }
 return result;
}
inline void partial(const float* input_acc,const Number* direction,const float* mass,const float* free,const float* jac,const float* weight,const float* target,const float* friction,const Number* metadata,Number* out,Number* scratch,unsigned lane,unsigned lanes){
 const Number impratio=metadata[0];const unsigned ls_iterations=unsigned(metadata[3]);
 Number* a=scratch;Number* value=scratch+128;for(unsigned i=0;i<54;i++)a[i]=Number(input_acc[i]);
 for(unsigned r=0;r<228;r++){if(inactive_contact_row(r,weight)){value[r]=0.;continue;}Number s=0.;for(unsigned j=0;j<54;j++)if(jac[r*64+j]!=0.f)s+=Number(jac[r*64+j])*a[j];value[r]=s-Number(target[r]);}
 // Along the search direction the mass objective is a scalar quadratic.
 // J*direction is reused at each candidate alpha (FP64 reassociation).
 Number* jacdir=scratch+768;
 for(unsigned r=0;r<228;r++){if(inactive_contact_row(r,weight)){jacdir[r]=0.;continue;}Number sum=0.;for(unsigned j=0;j<54;j++)if(jac[r*64+j]!=0.f)sum+=Number(jac[r*64+j])*direction[j];jacdir[r]=sum;}
 Number linear=0.,quadratic=0.;
 for(unsigned i=0;i<54;i++){Number ms=0.,md=0.;for(unsigned j=0;j<54;j++)if(mass[i*64+j]!=0.f){ms+=Number(mass[i*64+j])*(a[j]-Number(free[j]));md+=Number(mass[i*64+j])*direction[j];}linear+=direction[i]*ms;quadratic+=direction[i]*md;}

 Number* cache=scratch+1024;
 for(unsigned c=0;c<64;c++){
  const unsigned row=36+3*c;if(inactive_contact_row(row,weight))continue;
  Number* cached=cache+c*16;
  const Number f0=Number(friction[c*16]),f1=Number(friction[c*16+1]),mu=f0/sqrt(impratio),sc[3]={mu,f0,f1};
  cached[0]=mu;cached[1]=f0;cached[2]=f1;
  for(unsigned i=0;i<3;i++)cached[3+i]=value[row+i]*sc[i];
  const Region old=region(cached+3,mu);cached[6]=old.t;cached[7]=old.bottom?1.:0.;cached[8]=old.middle?1.:0.;
  cached[9]=Number(weight[row])/maximum(mu*mu*(1.+mu*mu),1e-15);
 }
 for(unsigned i=0;i<16;i++)out[i]=0.;
 Number alpha=1.;for(unsigned k=0;k<lane;k++)alpha*=.5;
 bool found=false;Number best=0.,best_alpha=0.;unsigned best_index=0;
 for(unsigned k=lane;k<=ls_iterations+1;k+=lanes){
  const Number used=k<=ls_iterations?alpha:0.;
  const Number cost=active_change(used,linear,quadratic,jacdir,weight,cache,value,scratch+384);
  if(!isfinite(cost)){out[4]=1.;return;}
  if(!found||cost<best){found=true;best=cost;best_alpha=used;best_index=k;}
  for(unsigned j=0;j<lanes;j++)alpha*=.5;
 }
 out[0]=best;out[1]=Number(best_index);out[2]=best_alpha;out[3]=found?1.:0.;
}
inline bool select(const Number* partials,unsigned lanes,Number& best,unsigned& best_index,Number& best_alpha){
 bool found=false;
 for(unsigned lane=0;lane<lanes;lane++){
  const Number* p=partials+lane*16;if(p[4]!=0.)return false;
  if(p[3]!=0. && (!found||p[0]<best||(p[0]==best&&unsigned(p[1])<best_index))){found=true;best=p[0];best_index=unsigned(p[1]);best_alpha=p[2];}
 }
 return found;
}
inline bool finish(const float* input_acc,const Number* direction,const float* mass,const float* smooth,const float* free,const float* jac,const float* weight,const float* target,const float* friction,const Number* metadata,Number best,unsigned best_index,Number best_alpha,Number* raw,Number* scratch){
 const Number impratio=metadata[0],scale=metadata[1],tolerance=metadata[2];
 Number* a=scratch;Number* value=scratch+128;for(unsigned i=0;i<54;i++)a[i]=Number(input_acc[i]);
 for(unsigned i=0;i<400;i++)raw[i]=0.;
 for(unsigned j=0;j<54;j++)raw[j]=a[j]+best_alpha*direction[j];
 for(unsigned r=0;r<228;r++){if(inactive_contact_row(r,weight)){value[r]=0.;continue;}Number s=0.;for(unsigned j=0;j<54;j++)if(jac[r*64+j]!=0.f)s+=Number(jac[r*64+j])*raw[j];value[r]=s-Number(target[r]);}
 Number cost=0.;Number* force=raw+64;Number* reaction=raw+320;
 for(unsigned r=0;r<36;r++){if(value[r]<0.){force[r]=-Number(weight[r])*value[r];cost+=.5*Number(weight[r])*value[r]*value[r];}}
 for(unsigned c=0;c<64;c++){
  const unsigned row=36+3*c;if(weight[row]==0.f&&weight[row+1]==0.f&&weight[row+2]==0.f)continue;const Number f0=Number(friction[c*16]),f1=Number(friction[c*16+1]),mu=f0/sqrt(impratio),u[3]={value[row]*mu,value[row+1]*f0,value[row+2]*f1};const Region zone=region(u,mu);
  if(zone.bottom){for(unsigned i=0;i<3;i++){force[row+i]=-Number(weight[row+i])*value[row+i];cost+=.5*Number(weight[row+i])*value[row+i]*value[row+i];}}
  if(zone.middle){const Number dm=Number(weight[row])/maximum(mu*mu*(1.+mu*mu),1e-15),residual=zone.n-mu*zone.t,normal=-dm*residual*mu;force[row]+=normal;force[row+1]+=-normal/zone.t*u[1]*f0;force[row+2]+=-normal/zone.t*u[2]*f1;cost+=.5*dm*residual*residual;}
 }
 Number norm2=0.,mass2=0.,smooth2=0.,reaction2=0.;
 for(unsigned i=0;i<54;i++){
  Number ma=0.,r=0.,md=0.;for(unsigned j=0;j<54;j++)if(mass[i*64+j]!=0.f){ma+=Number(mass[i*64+j])*raw[j];md+=Number(mass[i*64+j])*(raw[j]-Number(free[j]));}
  for(unsigned k=0;k<228;k++)if(jac[k*64+i]!=0.f){r+=Number(jac[k*64+i])*force[k];}
  reaction[i]=r;
  const Number gradient=ma-Number(smooth[i])-r;norm2+=gradient*gradient;mass2+=ma*ma;smooth2+=Number(smooth[i])*Number(smooth[i]);reaction2+=r*r;cost+=.5*(raw[i]-Number(free[i]))*md;
 }
 const Number norm=sqrt(norm2),balance=maximum(1.,maximum(sqrt(mass2),maximum(sqrt(smooth2),sqrt(reaction2))));
 const bool done=norm/scale<tolerance||((-best)/scale<tolerance&&norm/balance<1e-4);
 raw[384]=cost;raw[385]=norm;raw[386]=best;raw[387]=Number(best_index);raw[388]=best_alpha;raw[389]=done?1.:0.;
 return done;
}
}
