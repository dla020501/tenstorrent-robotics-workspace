"""Fuse single-use adjacent add/sub producers without reordering DD arithmetic."""
from pathlib import Path
from collections import Counter
import re
from .mujoco_dd_prepared_change_graph import build
ROOT=Path(__file__).parent

def generate():
 g,outputs=build();steps,_,_=g.schedule(outputs);uses=Counter(x for _,args,_ in g.nodes for x in args);uses.update(outputs)
 original=(ROOT/'kernels/mujoco_dd_prepared_change_compute_v1.cpp').read_text()
 prefix,body=original.split('void kernel_main()',1)
 chunks=re.split(r'(?= // node \d+:)',body)
 blocks={int(re.search(r'node (\d+):',x).group(1)):x for x in chunks[1:]}
 tail=' cb_pop_front(0,32);cb_reserve_back(31,1);cb_push_back(31,1);\n}\n'
 assert blocks[len(g.nodes)-1].endswith(tail);blocks[len(g.nodes)-1]=blocks[len(g.nodes)-1][:-len(tail)]
 cb=lambda slot:slot-len(g.inputs)+1
 def load(slot,dst):
  if slot<len(g.inputs):return f' cb_wait_front(0,32);copy_init(0);copy_tile(0,{slot*2},{dst});copy_tile(0,{slot*2+1},{dst+1});\n'
  return f' load_pair({cb(slot)},{dst});\n'
 codes={'add':1,'sub':5,'mul':2,'divseed':3};functions=[];out=[];pairs=[];i=len(g.inputs)
 while i<len(g.nodes):
  op,args,_=g.nodes[i]
  eligible=False
  if i+1<len(g.nodes):
   nxt,nargs,_=g.nodes[i+1]
   eligible=op in ('add','sub') and nxt in codes and len(nargs)==2 and nargs.count(i)==1 and uses[i]==1
  if not eligible:out.append(blocks[i]);i+=1;continue
  _,slot,operands,dead=steps[i];_,nextslot,noperands,ndead=steps[i+1]
  previous=nargs.index(i);extra=noperands[1-previous];name=f'fused_{i}'
  moves='sfpi::dst_reg[64+k]=sfpi::vFloat(sfpi::dst_reg[128+k]);sfpi::dst_reg[96+k]=sfpi::vFloat(sfpi::dst_reg[160+k]);' if previous==0 else 'sfpi::dst_reg[64+k]=sfpi::vFloat(sfpi::dst_reg[k]);sfpi::dst_reg[96+k]=sfpi::vFloat(sfpi::dst_reg[32+k]);sfpi::dst_reg[k]=sfpi::vFloat(sfpi::dst_reg[128+k]);sfpi::dst_reg[32+k]=sfpi::vFloat(sfpi::dst_reg[160+k]);'
  functions.append(f'inline void {name}(){{dd_step<{codes[op]}>();for(unsigned k=0;k<8;k++){{{moves}}}dd_step<{codes[nxt]}>();}}\n')
  block=f' // fused nodes {i},{i+1}\n tile_regs_acquire();\n'+load(operands[0],0)+load(operands[1],2)+load(extra,4)
  block+=f' MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,{name},0,VectorMode::RC));\n'
  for d in dead:
   if d>=len(g.inputs):block+=f' cb_pop_front({cb(d)},2);\n'
  block+=f' save_pair({cb(nextslot)});\n'
  for d in ndead:
   if d>=len(g.inputs) and d!=slot:block+=f' cb_pop_front({cb(d)},2);\n'
  out.append(block);pairs.append([i,i+1]);i+=2
 additions='#ifdef TRISC_MATH\nnamespace ckernel::sfpu {\n'+''.join(functions)+'}\n#endif\n'
 path=ROOT/'kernels/mujoco_dd_prepared_change_fused_compute_v2.cpp'
 if path.exists():raise FileExistsError(path)
 path.write_text(prefix+additions+'void kernel_main()'+chunks[0]+''.join(out)+tail)
 return {'fused_pairs':pairs,'saved_intermediate_pairs':len(pairs),'nodes':len(g.nodes)}
if __name__=='__main__':print(generate())
