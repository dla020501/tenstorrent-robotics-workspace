"""Independent extended-precision contact cost oracle, audit only."""
import numpy as np
def contact_change(ja,jd,target,weight,friction,impratio):
 alpha=np.array([2.**-i for i in range(51)]+[0.],np.longdouble)[:,None,None]
 def expand(x):return np.broadcast_to(x,(52,16,64)).reshape(1664,32)
 contact=(ja-target)[:,36:228].reshape(16,64,3);derivative=jd[:,36:228].reshape(16,64,3);weights=weight[:,36:228].reshape(16,64,3)
 v=[expand(contact[:,:,i]) for i in range(3)];dv=[(alpha*derivative[:,:,i]).reshape(1664,32) for i in range(3)];d=[expand(weights[:,:,i]) for i in range(3)];f0=expand(friction[:,:,0]);f1=expand(friction[:,:,1]);mu=f0/np.sqrt(np.longdouble(impratio));sc=[mu,f0,f1];u=[a*b for a,b in zip(v,sc)];du=[a*b for a,b in zip(dv,sc)];following=[a+b for a,b in zip(u,du)]
 def region(u):
  n,x,y=u;t=np.sqrt(x*x+y*y);bottom=((t<=0)&(n<0))|((t>0)&(mu*n+t<=0));middle=(t>0)&(n<mu*t)&(mu*n+t>0);return t,bottom,middle,n-mu*t
 ot,ob,om,orr=region(u);nt,nb,nm,nrr=region(following);expected=np.zeros_like(ot)
 for vi,delta,weight in zip(v,dv,d):
  before=np.where(ob,vi,0);after=np.where(nb,vi+delta,0);change=np.where(ob&nb,delta,after-before);expected+=.5*weight*change*(2*before+change)
 denominator=ot+nt;dt=(du[1]*(2*u[1]+du[1])+du[2]*(2*u[2]+du[2]))/np.where(denominator>0,denominator,1)
 before=np.where(om,orr,0);after=np.where(nm,nrr,0);change=np.where(om&nm,du[0]-mu*dt,after-before);dm=d[0]/np.maximum(mu*mu*(1+mu*mu),np.longdouble(1e-15));expected+=.5*dm*change*(2*before+change)
 expected=expected.reshape(832,64).sum(axis=1,keepdims=True)
 return expected
