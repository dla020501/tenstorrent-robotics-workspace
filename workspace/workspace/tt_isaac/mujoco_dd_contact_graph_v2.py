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
  free=list(range(31));slots={};steps=[];peak=0
  for i,(op,args,value) in enumerate(self.nodes):
   assert free,'contact graph exceeds 32 CB slots'
   slot=free.pop(0);operands=[slots[x] for x in args];slots[i]=slot;dead=[]
   for x in args:
    uses[x]-=1
    if uses[x]==0:dead.append(slots.pop(x))
   steps.append((i,slot,operands,dead));peak=max(peak,len(slots)+len(dead));free.extend(cb for cb in dead if cb>=len(self.inputs));free.sort()
  return steps,[slots[x] for x in outputs],peak

def build():
 g=Graph();v=[g.input(f'v{i}') for i in range(3)];d=[g.input(f'd{i}') for i in range(3)];f0=g.input('f0');f1=g.input('f1');mu=g.input('mu')
 g.zero=g.const(0.);g.one=g.const(1.);half=g.const(.5);floor=g.const(1e-15)
 n=g.mul(v[0],mu);x=g.mul(v[1],f0);y=g.mul(v[2],f1);t=g.sqrt(g.add(g.mul(x,x),g.mul(y,y)))
 mnpt=g.add(g.mul(mu,n),t);mt=g.mul(mu,t);tp=g.lt(g.zero,t);pos=g.lt(g.zero,mnpt)
 bottom=g.choose(tp,g.sub(g.one,pos),g.lt(n,g.zero));middle=g.mul(g.mul(tp,g.lt(n,mt)),pos)
 mu2=g.mul(mu,mu);den=g.mul(mu2,g.add(g.one,mu2));den=g.choose(g.lt(den,floor),floor,den);dm=g.div(d[0],den)
 residual=g.sub(n,mt);normal=g.sub(g.zero,g.mul(g.mul(dm,residual),mu));safe_t=g.choose(tp,t,g.one);tangent=g.div(g.sub(g.zero,normal),safe_t)
 midforces=[normal,g.mul(g.mul(tangent,x),f0),g.mul(g.mul(tangent,y),f1)]
 forces=[g.add(g.choose(bottom,g.sub(g.zero,g.mul(di,vi)),g.zero),g.choose(middle,mf,g.zero)) for vi,di,mf in zip(v,d,midforces)]
 bottom_cost=g.zero
 for vi,di in zip(v,d):bottom_cost=g.add(bottom_cost,g.mul(di,g.mul(vi,vi)))
 cost=g.mul(half,g.add(g.choose(bottom,bottom_cost,g.zero),g.choose(middle,g.mul(dm,g.mul(residual,residual)),g.zero)))
 outputs=[*forces,cost,bottom,middle];return g,outputs

if __name__=='__main__':
 g,o=build();steps,slots,peak=g.schedule(o);print(len(g.nodes),peak,slots)
