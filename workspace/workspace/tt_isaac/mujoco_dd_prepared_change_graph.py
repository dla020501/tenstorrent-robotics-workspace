"""Straight-line two-FP32 contact equations, with liveness-based on-chip slots."""
from collections import Counter
class Graph:
 def __init__(self):self.nodes=[];self.inputs=[]
 def node(self,op,*args,value=None):
  i=len(self.nodes);self.nodes.append((op,args,value));return i
 def input(self,name):
  i=self.node('input',value=name);self.inputs.append(i);return i
 def const(self,x):return self.node('const',value=x)
 def add(self,a,b):return self.node('add',a,b)
 def sub(self,a,b):return self.node('sub',a,b)
 def mul(self,a,b):return self.node('mul',a,b)
 def div(self,a,b):
  q=self.node('divseed',a,b);r=self.sub(a,self.mul(b,q));return self.add(q,self.node('divseed',r,b))
 def sqrt(self,a):
  q=self.node('sqrtseed',a);r=self.sub(a,self.mul(q,q));den=self.add(q,q)
  # Zero has an exact zero root; avoid evaluating reciprocal(0).
  safe=self.node('select',self.node('lt',self.zero,den),den,self.one)
  return self.add(q,self.node('divseed',r,safe))
 def choose(self,c,a,b):return self.node('select',c,a,b)
 def lt(self,a,b):return self.node('lt',a,b)
 def schedule(self,outputs):
  uses=Counter(x for _,args,_ in self.nodes for x in args);uses.update(outputs)
  free=list(range(len(self.inputs)+30));slots={};steps=[];peak=0
  for i,(op,args,value) in enumerate(self.nodes):
   assert free,'graph exceeds 30 temporary CB slots'
   slot=free.pop(0);operands=[slots[x] for x in args];slots[i]=slot;dead=[]
   for x in args:
    uses[x]-=1
    if uses[x]==0:dead.append(slots.pop(x))
   steps.append((i,slot,operands,dead));peak=max(peak,len(slots)+len(dead));free.extend(cb for cb in dead if cb>=len(self.inputs));free.sort()
  return steps,[slots[x] for x in outputs],peak

def build():
 g=Graph();ja=[g.input(f'ja{i}') for i in range(3)];target=[g.input(f'target{i}') for i in range(3)];jd=[g.input(f'jd{i}') for i in range(3)];d=[g.input(f'd{i}') for i in range(3)];f0=g.input('f0');f1=g.input('f1');impratio=g.input('impratio');alpha=g.input('alpha')
 g.zero=g.const(0.);g.one=g.const(1.);half=g.const(.5);floor=g.const(1e-15)
 v=[g.sub(a,b) for a,b in zip(ja,target)];dv=[g.mul(alpha,a) for a in jd];mu=g.div(f0,g.sqrt(impratio))
 def region(u):
  n,x,y=u;t=g.sqrt(g.add(g.mul(x,x),g.mul(y,y)));tp=g.lt(g.zero,t);mt=g.mul(mu,t);positive=g.lt(g.zero,g.add(g.mul(mu,n),t));bottom=g.choose(tp,g.sub(g.one,positive),g.lt(n,g.zero));middle=g.mul(g.mul(tp,g.lt(n,mt)),positive);return t,bottom,middle,g.sub(n,mt)
 sc=[mu,f0,f1];u=[g.mul(a,b) for a,b in zip(v,sc)];du=[g.mul(a,b) for a,b in zip(dv,sc)];after=[g.add(a,b) for a,b in zip(u,du)]
 old_t,old_bottom,old_middle,old_residual=region(u);new_t,new_bottom,new_middle,new_residual=region(after)
 both_bottom=g.mul(old_bottom,new_bottom);result=g.zero
 for vi,delta,weight in zip(v,dv,d):
  before=g.choose(old_bottom,vi,g.zero);following=g.choose(new_bottom,g.add(vi,delta),g.zero);change=g.choose(both_bottom,delta,g.sub(following,before));term=g.mul(g.mul(half,weight),g.mul(change,g.add(g.add(before,before),change)));result=g.add(result,term)
 denominator=g.add(old_t,new_t);denominator=g.choose(g.lt(g.zero,denominator),denominator,g.one)
 dt=g.div(g.add(g.mul(du[1],g.add(g.add(u[1],u[1]),du[1])),g.mul(du[2],g.add(g.add(u[2],u[2]),du[2]))),denominator)
 before=g.choose(old_middle,old_residual,g.zero);following=g.choose(new_middle,new_residual,g.zero);change=g.choose(g.mul(old_middle,new_middle),g.sub(du[0],g.mul(mu,dt)),g.sub(following,before))
 mu2=g.mul(mu,mu);den=g.mul(mu2,g.add(g.one,mu2));den=g.choose(g.lt(den,floor),floor,den);dm=g.div(d[0],den)
 result=g.add(result,g.mul(g.mul(half,dm),g.mul(change,g.add(g.add(before,before),change))))
 return g,[result]
if __name__=='__main__':
 g,o=build();steps,slots,peak=g.schedule(o);print(len(g.nodes),peak,slots,max(x[1] for x in steps))
