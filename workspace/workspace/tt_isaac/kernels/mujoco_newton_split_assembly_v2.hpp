#pragma once
#include <math.h>
// Same elliptic cone equations as jax_newton.py, evaluated in software FP64.
// Compact layout: 36 unilateral limits followed by 64 condim=3 contacts.
namespace mujoco_newton_fp64 {
constexpr unsigned NV=54, NR=228, NC=64;
inline void cone(const float* acc,const float* jac,const float* weight,const float* target,const float* friction,double impratio,double* force,double* active,double* curvature,unsigned lane,unsigned lanes){
 double value[NR];
 for(unsigned r=0;r<NR;r++){if((r<36?r:(r-36)/3)%lanes!=lane)continue;double v=0.;for(unsigned j=0;j<NV;j++)if(jac[r*64+j]!=0.f)v+=double(jac[r*64+j])*double(acc[j]);value[r]=v-double(target[r]);force[r]=0.;active[r]=0.;}
 for(unsigned r=lane;r<36;r+=lanes){if(value[r]<0.){active[r]=double(weight[r]);force[r]=-double(weight[r])*value[r];}}
 for(unsigned c=lane;c<NC;c+=lanes){
  const unsigned row=36+3*c;double* h=curvature+c*9;for(unsigned k=0;k<9;k++)h[k]=0.;
  const double f0=double(friction[c*16]),f1=double(friction[c*16+1]),mu=f0/sqrt(impratio),sc[3]={mu,f0,f1};
  const double u[3]={value[row]*mu,value[row+1]*f0,value[row+2]*f1};
  const double n=u[0],t=sqrt(u[1]*u[1]+u[2]*u[2]);
  const bool bottom=(t<=0. && n<0.)||(t>0. && mu*n+t<=0.);
  const bool middle=t>0. && n<mu*t && mu*n+t>0.;
  if(bottom){for(unsigned i=0;i<3;i++){active[row+i]=double(weight[row+i]);force[row+i]=-double(weight[row+i])*value[row+i];}}
  if(middle){
   const double denom=mu*mu*(1.+mu*mu),dm=double(weight[row])/(denom>1e-15?denom:1e-15);
   const double normal=-dm*(n-mu*t)*mu;force[row]+=normal;
   force[row+1]+=-normal/t*u[1]*f0;force[row+2]+=-normal/t*u[2]*f1;
   h[0]=1.;h[1]=h[3]=-mu/t*u[1];h[2]=h[6]=-mu/t*u[2];
   const double t3=t*t*t,scale=mu*n/(t3>1e-15?t3:1e-15),diagonal=mu*mu-mu*n/t;
   for(unsigned i=1;i<3;i++)for(unsigned j=1;j<3;j++)h[i*3+j]=scale*u[i]*u[j]+(i==j?diagonal:0.);
   for(unsigned i=0;i<3;i++)for(unsigned j=0;j<3;j++)h[i*3+j]*=dm*sc[i]*sc[j];
  }
 }
}
inline void weighted_jacobian(const float* jac,const double* active,const double* curvature,double* product,unsigned lane,unsigned lanes){
 for(unsigned r=0;r<NR;r++){
  if((r<36?r:(r-36)/3)%lanes!=lane)continue;
  for(unsigned j=54;j<64;j++)product[r*64+j]=0.;
  bool nonzero=active[r]!=0.;
  if(r>=36){const unsigned c=(r-36)/3,i=(r-36)%3;for(unsigned k=0;k<3;k++)nonzero=nonzero||curvature[c*9+i*3+k]!=0.;}
  if(!nonzero){for(unsigned j=0;j<NV;j++)product[r*64+j]=0.;continue;}
  for(unsigned j=0;j<NV;j++){
   double value=active[r]*double(jac[r*64+j]);
   if(r>=36){const unsigned c=(r-36)/3,i=(r-36)%3;for(unsigned k=0;k<3;k++){const double h=curvature[c*9+i*3+k],x=double(jac[(36+3*c+k)*64+j]);if(!((h==0. && isfinite(x))||(x==0. && isfinite(h))))value+=h*x;}}
   product[r*64+j]=value;
  }
 }
}

inline void matrix_row(unsigned i,const float* mass,const float* jac,const double* product,double* output){
 // Exact zero Jacobian entries contribute zero for finite validated inputs.
 // Keep increasing row order, preserving the original FP64 sum order.
 unsigned rows[NR],count=0;
 for(unsigned r=0;r<NR;r++)if(jac[r*64+i]!=0.f)rows[count++]=r;
 for(unsigned j=0;j<NV;j++){double value=0.;for(unsigned k=0;k<count;k++){const unsigned r=rows[k];if(product[r*64+j]!=0.)value+=double(jac[r*64+i])*product[r*64+j];}output[j]=double(mass[i*64+j])+value;}
 for(unsigned j=NV;j<64;j++)output[j]=0.;
}
inline void gradient(const float* acc,const float* mass,const float* smooth,const float* jac,const double* force,double* grad,double* reaction,unsigned lane,unsigned lanes){
 for(unsigned i=lane;i<NV;i+=lanes){double ma=0.,r=0.;for(unsigned j=0;j<NV;j++)if(mass[i*64+j]!=0.f)ma+=double(mass[i*64+j])*double(acc[j]);for(unsigned k=0;k<NR;k++)if(jac[k*64+i]!=0.f && force[k]!=0.)r+=double(jac[k*64+i])*force[k];reaction[i]=r;grad[i]=ma-double(smooth[i])-r;}
 for(unsigned i=NV;i<64;i++)grad[i]=reaction[i]=0.;
}
}
