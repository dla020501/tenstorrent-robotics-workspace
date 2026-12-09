from pathlib import Path
import shutil
d=Path(__file__).resolve().parent;s=Path('/data/s2/minseok/fp32-nov29/policies-b')
for key in ('sim_eval_dream.py','sim_dream.py'):
 shutil.copy2(s/key,d/key)
p=d/'sim.py';v=p.read_text().replace("int(cmd[1])","int(cmd[1]) if isinstance(cmd,tuple) else 0");p.write_text(v)
v=(s/'smol_full_roll.py').read_text()
v=v.replace("choices=['cpu','tt']","choices=['base','cpu','tt']")
a=v.index('state=torch.load');b=v.index('proc=BatchProcessor',a)
v=v[:a]+"if a.trained!='base':\n"+''.join(' '+l+'\n' for l in v[a:b].splitlines())+v[b:]
v=v.replace("scope='All 99.88M trainable action-expert parameters from complete two-step update; CPU original LeRobot evaluation, genuine 10-step receding horizon'","scope='Original step-1000 policy, zero additional updates; same CPU evaluator as the two updated policies'")
(d/'smol_full_roll.py').write_text(v)
v=(s/'dream_retrained.py').read_text().replace("head.load_state_dict(torch.load(root/'generated'/('dream_'+tr+'.pt'),weights_only=True))","head.load_state_dict(initial if tr=='base' else torch.load(root/'generated'/('dream_'+tr+'.pt'),weights_only=True))").replace("two real SGD updates on final DiT projection","zero additional updates on public checkpoint")
(d/'dream_retrained.py').write_text(v)
