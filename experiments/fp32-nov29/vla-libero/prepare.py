"""Isolate original model code, apply explicit FP32 casts and select one supervised action projection."""
import json
import shutil
from pathlib import Path
root=Path(__file__).resolve().parent
old=Path('/data/s2/minseok/vla7')
video=Path('/data/s2/minseok/vla-web-replays/libero')
src=root/'src';src.mkdir(exist_ok=True)
for n in ['results','logs','clips']:(root/n).mkdir(exist_ok=True)
for n in ['downloads','tokens']:
    if not (root/n).exists():(root/n).symlink_to(old/n)
for model in ['openvla-oft','VLA-Adapter','MergeVLA']:
    src_model=old/'src'/model/'prismatic'
    dst_model=src/model/'prismatic'
    shutil.copytree(src_model,dst_model,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    for fp in (dst_model/'extern/hf/modeling_prismatic.py',dst_model/'models/action_heads.py'):
        text=fp.read_text().replace('torch.bfloat16','torch.float32').replace('.bfloat16()','.float()')
        for bound in ['q01','q99','min','max']:
            text=text.replace(f'np.array(action_norm_stats["{bound}"])',f'np.array(action_norm_stats["{bound}"],dtype=np.float32)')
        fp.write_text(text)
for name in ('pi0_torch','oft_torch','adapter_torch','merge_tall'):
    s=(old/(name+'.py')).read_text()
    s='import os\nimport collections\n'+s
    s=s.replace('from tt_smolvla.tt_backend import TTLinear,TTBackend','from vector_backend import TTLinear,TTBackend')
    s=s.replace('from tt_smolvla.tt_backend import TTBackend,TTLinear','from vector_backend import TTBackend,TTLinear')
    s=s.replace('torch.bfloat16','torch.float32').replace('.bfloat16()','.float()')
    s=s.replace("torch.set_num_threads(5)","torch.set_num_threads(6);torch.set_float32_matmul_precision('highest')").replace("torch.set_num_threads(4)","torch.set_num_threads(6);torch.set_float32_matmul_precision('highest')")
    s=s.replace("np.array(stat['q01'])","np.array(stat['q01'],dtype=np.float32)").replace("np.array(stat['q99'])","np.array(stat['q99'],dtype=np.float32)")
    s=s.replace("def norm(x,stat):\n", "def norm(x,stat):\n    x=np.asarray(x,dtype=np.float32)\n")
    s=s.replace("d['actions'][t+1:t+9].copy()", "d['actions'][t+1:t+9].astype(np.float32)")
    s=s.replace("    a[:,6]=-np.sign", "    assert a.dtype==np.float32,a.dtype\n    a[:,6]=-np.sign")
    s=s.replace("d=before['cpu']-before['tt'];res.update", "d=before['cpu']-before['tt'];assert d.dtype in (np.float32,torch.float32),d.dtype;res.update")
    if name in ['adapter_torch','oft_torch']:
        start=s.index('def wrap(module):')
        end=s.index('cached=[]',start)
        s=s[:start]+"head.model.fc2=Dense(head.model.fc2.float(),be).requires_grad_(True)\n"+s[end:]
        s=s.replace("be.enabled=ev=='tt';row=evaluate(", "be.enabled=ev=='tt';os.environ['REPLAY_SERIES']='"+name+"-'+tr+'-'+ev;row=evaluate(")
        s=s.replace("be.enabled=False\nfor s,y", "res['scope']='Frozen full FP32 CPU backbone, action head and preprocessing; only final action head projection trained, CPU optimizer and bias, selected backend computes projection and its weight gradient. Two SGD L1 steps.'\nbe.enabled=False\nfor s,y")
    if name=='merge_tall':
        s=s.replace("orig=readers[0].get_tensor(k)","orig=readers[0].get_tensor(k).float()").replace("a=[r.get_tensor(k) for r in readers]","a=[r.get_tensor(k).float() for r in readers]")
        s=s.replace("    r=evaluate(","    os.environ['REPLAY_SERIES']='merge_tall-'+tr+'-'+ev\n    r=evaluate(")
        s=s.replace("counts=dict(be.counts));output","counts=dict(be.counts),max_weight_difference=max(float((params['cpu'][k]-params['tt'][k]).abs().max()) for k in params['cpu']));output")
    if name=='pi0_torch':
        start=s.index('count=0\nfor layer')
        end=s.index('m.model.action_out_proj=',start)
        s=s[:start]+'count=0\n'+s[end:]
        s=s.replace('    z=evaluate(', "    os.environ['REPLAY_SERIES']='pi0_torch-'+tr+'-'+ev\n    z=evaluate(")
        s=s.replace("params={};before={}","res['scope']='Full FP32 frozen pi0 LeRobot checkpoint, only 32-channel action_out_proj trained. Official flow matching objective, two SGD steps.'\nparams={};before={}")
        s=s.replace("counts=dict(be.counts));save()","counts=dict(be.counts),max_weight_difference=max(float((a-b).abs().max()) for a,b in zip(params['cpu'],params['tt'])));save()")
    var='output' if name=='merge_tall' else 'out'
    models="{'policy':m}" if name=='pi0_torch' else "{'backbone':net,'action_head':head,'proprio':prop}"
    audit=("res['float_parameter_elements']={k:dict(collections.Counter({str(dtype):sum(p.numel() for p in mod.parameters() if p.dtype==dtype) for dtype in {p.dtype for p in mod.parameters()}})) for k,mod in "+models+".items()}\n"
           "assert all(set(counts)=={'torch.float32'} for counts in res['float_parameter_elements'].values()),res['float_parameter_elements']\n"
           "res['seed']=7;res['chip']=os.environ['TT_VISIBLE_DEVICES'];res['inference_scope']='CPU FP32 frozen policy; only trainable final output projection uses selected evaluation backend'\n"
           "res['error_arithmetic']='FP32 subtraction, abs and mean'\n"
           +var+".write_text(json.dumps(res,indent=2))\n")
    pos=s.index("params={};before={}")
    s=s[:pos]+audit+s[pos:]
    s=s.replace('/workspace/workspace/outputs/vla7/',str(root/'results')+'/')
    (root/(name+'.py')).write_text(s)
sim=(video/'sim.py').read_text().replace('            gate.on=(i==len(acts)-1)','            recorder.action(act)\n            gate.on=(i==len(acts)-1)')
(root/'sim.py').write_text(sim)
rec=(video/'record.py').read_text().replace('import fcntl, json, os, subprocess','import fcntl, json, os, subprocess, hashlib').replace('        self.frames=0','        self.frames=0\n        self.actions=hashlib.sha256()').replace('    def frame(self, env):',"    def action(self,act):\n        self.actions.update(np.asarray(act,dtype='<f4').tobytes())\n    def frame(self, env):")
rec=rec.replace("self.path.with_suffix('.json').write_text(json.dumps(dict(success=success,steps=steps,frames=self.frames)))","row=dict(success=success,steps=steps,frames=self.frames,video=str(self.path),sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),actions_sha256=self.actions.hexdigest())\n        self.path.with_suffix('.json').write_text(json.dumps(row))\n        Path(os.environ['FP32_RUN'],'last_capture.json').write_text(json.dumps(row))")
rec=rec.replace('self.actions=hashlib.sha256()','self.actions=hashlib.sha256()\n        self.trace=[]').replace("        self.actions.update(np.asarray(act,dtype='<f4').tobytes())","        values=np.asarray(act,dtype='<f4')\n        self.trace.append(values.copy())\n        self.actions.update(values.tobytes())").replace("        row=dict(success=","        trace_path=self.path.with_suffix('.actions.npy')\n        np.save(trace_path,np.stack(self.trace))\n        row=dict(action_trace=str(trace_path),success=")
(root/'record.py').write_text(rec)
ev=(video/'sim_eval.py').read_text().replace('import os,time,subprocess,tempfile,sys,hashlib','import os,time,subprocess,tempfile,sys,hashlib,json').replace("return {'success':row[1]", "return {**json.loads(Path(os.environ['FP32_RUN'],'last_capture.json').read_text()),'success':row[1]")
(root/'sim_eval.py').write_text(ev)
