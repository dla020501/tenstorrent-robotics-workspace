#pragma once
#include <math.h>
namespace mujoco_newton_fp64_search {
inline double maximum(double a,double b){return a>b?a:b;}
inline double minimum(double a,double b){return a<b?a:b;}
struct Region {double n,t;bool bottom,middle;};
inline Region region(const double* u,double mu){const double n=u[0],t=sqrt(u[1]*u[1]+u[2]*u[2]);return {n,t,(t<=0.&&n<0.)||(t>0.&&mu*n+t<=0.),t>0.&&n<mu*t&&mu*n+t>0.};}
// Stable factored objective differences; no subtraction of large total costs.
inline double change(double alpha,double linear,double quadratic,const double* jacdir,const float* weight,const float* friction,double impratio,const double* value,double* scratch){
 double result=alpha*linear+.5*alpha*alpha*quadratic;
 double* delta=scratch+64;for(unsigned r=0;r<228;r++)delta[r]=alpha*jacdir[r];
 for(unsigned r=0;r<36;r++){const double old=minimum(value[r],0.),next=minimum(value[r]+delta[r],0.),d=(value[r]<0.&&value[r]+delta[r]<0.)?delta[r]:next-old;result+=.5*double(weight[r])*d*(2.*old+d);}
 for(unsigned c=0;c<64;c++){
  const unsigned row=36+3*c;if(weight[row]==0.f&&weight[row+1]==0.f&&weight[row+2]==0.f)continue;const double f0=double(friction[c*16]),f1=double(friction[c*16+1]),mu=f0/sqrt(impratio),sc[3]={mu,f0,f1};
  double u[3],du[3],next[3];for(unsigned i=0;i<3;i++){u[i]=value[row+i]*sc[i];du[i]=delta[row+i]*sc[i];next[i]=u[i]+du[i];}
  const Region old=region(u,mu),after=region(next,mu);
  for(unsigned i=0;i<3;i++){const double before=old.bottom?value[row+i]:0.,following=after.bottom?(value[row+i]+delta[row+i]):0.,d=(old.bottom&&after.bottom)?delta[row+i]:following-before;result+=.5*double(weight[row+i])*d*(2.*before+d);}
  const double denominator=old.t+after.t>0.?old.t+after.t:1.,dt=(du[1]*(2.*u[1]+du[1])+du[2]*(2.*u[2]+du[2]))/denominator;
  const double before=old.middle?old.n-mu*old.t:0.,following=after.middle?after.n-mu*after.t:0.,d=(old.middle&&after.middle)?du[0]-mu*dt:following-before;
  const double dm=double(weight[row])/maximum(mu*mu*(1.+mu*mu),1e-15);result+=.5*dm*d*(2.*before+d);
 }
 return result;
}
// raw: acceleration[0:54], force[64:292], reaction[320:374], diagnostics[384:].
inline bool advance(const float* input_acc,const double* direction,const float* mass,const float* smooth,const float* free,const float* jac,const float* weight,const float* target,const float* friction,const double* metadata,double* raw,double* scratch){
 const double impratio=metadata[0],scale=metadata[1],tolerance=metadata[2];const unsigned ls_iterations=unsigned(metadata[3]);
 double* a=scratch;double* value=scratch+128;for(unsigned i=0;i<54;i++)a[i]=double(input_acc[i]);
 for(unsigned r=0;r<228;r++){double s=0.;for(unsigned j=0;j<54;j++)if(jac[r*64+j]!=0.f)s+=double(jac[r*64+j])*a[j];value[r]=s-double(target[r]);}
 // Along the search direction the mass objective is a scalar quadratic.
 // J*direction is reused at each candidate alpha (FP64 reassociation).
 double* jacdir=scratch+768;
 for(unsigned r=0;r<228;r++){double sum=0.;for(unsigned j=0;j<54;j++)if(jac[r*64+j]!=0.f)sum+=double(jac[r*64+j])*direction[j];jacdir[r]=sum;}
 double linear=0.,quadratic=0.;
 for(unsigned i=0;i<54;i++){double ms=0.,md=0.;for(unsigned j=0;j<54;j++)if(mass[i*64+j]!=0.f){ms+=double(mass[i*64+j])*(a[j]-double(free[j]));md+=double(mass[i*64+j])*direction[j];}linear+=direction[i]*ms;quadratic+=direction[i]*md;}
 double best=0.,best_alpha=0.,alpha=1.;unsigned best_index=0;
 for(unsigned k=0;k<=ls_iterations+1;k++){
  const double used=k<=ls_iterations?alpha:0.;
  const double cost=change(used,linear,quadratic,jacdir,weight,friction,impratio,value,scratch+384);
  if(k==0||cost<best){best=cost;best_alpha=used;best_index=k;}alpha*=.5;
 }
 for(unsigned i=0;i<400;i++)raw[i]=0.;
 for(unsigned j=0;j<54;j++)raw[j]=a[j]+best_alpha*direction[j];
 for(unsigned r=0;r<228;r++){double s=0.;for(unsigned j=0;j<54;j++)if(jac[r*64+j]!=0.f)s+=double(jac[r*64+j])*raw[j];value[r]=s-double(target[r]);}
 double cost=0.;double* force=raw+64;double* reaction=raw+320;
 for(unsigned r=0;r<36;r++){if(value[r]<0.){force[r]=-double(weight[r])*value[r];cost+=.5*double(weight[r])*value[r]*value[r];}}
 for(unsigned c=0;c<64;c++){
  const unsigned row=36+3*c;if(weight[row]==0.f&&weight[row+1]==0.f&&weight[row+2]==0.f)continue;const double f0=double(friction[c*16]),f1=double(friction[c*16+1]),mu=f0/sqrt(impratio),u[3]={value[row]*mu,value[row+1]*f0,value[row+2]*f1};const Region zone=region(u,mu);
  if(zone.bottom){for(unsigned i=0;i<3;i++){force[row+i]=-double(weight[row+i])*value[row+i];cost+=.5*double(weight[row+i])*value[row+i]*value[row+i];}}
  if(zone.middle){const double dm=double(weight[row])/maximum(mu*mu*(1.+mu*mu),1e-15),residual=zone.n-mu*zone.t,normal=-dm*residual*mu;force[row]+=normal;force[row+1]+=-normal/zone.t*u[1]*f0;force[row+2]+=-normal/zone.t*u[2]*f1;cost+=.5*dm*residual*residual;}
 }
 double norm2=0.,mass2=0.,smooth2=0.,reaction2=0.;
 for(unsigned i=0;i<54;i++){
  double ma=0.,r=0.,md=0.;for(unsigned j=0;j<54;j++)if(mass[i*64+j]!=0.f){ma+=double(mass[i*64+j])*raw[j];md+=double(mass[i*64+j])*(raw[j]-double(free[j]));}
  for(unsigned k=0;k<228;k++)if(jac[k*64+i]!=0.f){r+=double(jac[k*64+i])*force[k];}
  reaction[i]=r;
  const double gradient=ma-double(smooth[i])-r;norm2+=gradient*gradient;mass2+=ma*ma;smooth2+=double(smooth[i])*double(smooth[i]);reaction2+=r*r;cost+=.5*(raw[i]-double(free[i]))*md;
 }
 const double norm=sqrt(norm2),balance=maximum(1.,maximum(sqrt(mass2),maximum(sqrt(smooth2),sqrt(reaction2))));
 const bool done=norm/scale<tolerance||((-best)/scale<tolerance&&norm/balance<1e-4);
 raw[384]=cost;raw[385]=norm;raw[386]=best;raw[387]=double(best_index);raw[388]=best_alpha;raw[389]=done?1.:0.;
 return done;
}
}
