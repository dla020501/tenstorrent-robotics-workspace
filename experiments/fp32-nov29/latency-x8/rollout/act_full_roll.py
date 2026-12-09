"""Cross-evaluate full 51.6M-parameter ACT checkpoints on CPU and native Blackhole."""
from pathlib import Path
from pcie_proof import inspect
from multiprocessing.connection import Listener
import hashlib,json,subprocess,os,time
import numpy as np,torch
def eval_all(here,base,weights,batches,maker,metrics,released=False):
    stage=here/('act-release' if released else 'act-full')
    cpus={}
    rows=[];fixed={}
    state={k:torch.load(stage/(k+'.pt'),map_location='cpu',weights_only=True) for k in weights}
    trainable=[name for name,_ in maker().named_parameters()]
    diffs=[(state['cpu'][k]-state['tt'][k]).abs() for k in trainable] if not released else [torch.zeros(1,dtype=torch.float32)]
    report=dict(scope='All trainable ACT parameters. Native FP32 tensor path, FP32 accumulation; native matrix arithmetic may be TF32. 20 vector LayerNorms, explicit convolution gradients. Rollout uses 100-step original unnormalized action chunks, simulator CPU.',rollouts=rows,fixed=fixed,trained_max_weight_difference=max(d.max().item() for d in diffs),trained_mae=(torch.stack([d.sum(dtype=torch.float32) for d in diffs]).sum(dtype=torch.float32)/sum(d.numel() for d in diffs)).item())
    if released:
        report={'scope':'Official released ACT model before the two updates, original published weights. Same native layout, environment and initial camera/state protocol as the full-training cross-evaluation.','rollouts':rows,'fixed':fixed}
    report['checkpoint_sha256']={}
    for key in weights:
        with (stage/(key+'.pt')).open('rb') as handle:report['checkpoint_sha256'][key]=hashlib.file_digest(handle,'sha256').hexdigest()
    def save():(stage/'rollout.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    eval_pairs=[('release','cpu'),('release','tt')] if released else [('cpu','cpu'),('cpu','tt'),('tt','cpu'),('tt','tt')]
    for tr,ev in eval_pairs:
        print('START',tr,ev,time.monotonic(),flush=True)
        model=maker();model.load_state_dict(state[tr]);model.eval()
        dev=torch.device('cpu') if ev=='cpu' else __import__('torch_xla').device()
        model.to(dev)
        inspect('before:'+tr+'-'+ev,'rollout',ev=='tt')
        with torch.no_grad():
            trial=torch.cat([model.predict_action_chunk({k:v.to(dev) for k,v in b.items() if k.startswith('observation.')}).detach().cpu() for b in batches])
            assert trial.dtype==torch.float32 and trial.isfinite().all()
            if ev=='cpu':cpus[tr]=trial
            else:
                diff=(cpus[tr]-trial).abs()
                fixed[tr]=dict(values=diff.numel(),mae=diff.mean(dtype=torch.float32).item(),max=diff.max().item());save()
            path='/tmp/ftact-'+str(os.getpid())+'.sock';server=Listener(path)
            clip=here/'videos'/f'act-full-{tr}-{ev}.mp4'
            env=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1')
            for key in ('PYTHONPATH','LD_LIBRARY_PATH'):env.pop(key,None)
            child=subprocess.Popen(['bash',str(here/'act_full_sim.sh'),path,str(clip)],env=env)
            try:
                import socket
                server._listener._socket.settimeout(2)
                while child.poll() is None:
                    try:conn=server.accept();break
                    except socket.timeout:continue
                else:raise RuntimeError(f'ALOHA worker exited during startup: {child.returncode}')
                start=time.monotonic()
                while True:
                    data=conn.recv()
                    if data[0]=='done':
                        rows.append(dict(train=tr,eval=ev,seconds=time.monotonic()-start,**data[1]));save();break
                    _,im,st=data
                    x=torch.from_numpy(im.copy()).permute(2,0,1).unsqueeze(0).to(torch.float32)/255
                    batch={'observation.images.top':x.to(dev),'observation.state':torch.tensor(st.copy(),dtype=torch.float32)[None].to(dev)}
                    conn.send(model.predict_action_chunk(batch).detach().cpu()[0].numpy())
                conn.close();child.wait(timeout=30)
                assert child.returncode==0
            finally:
                if child.poll() is None:child.terminate()
                server.close()
        inspect('after:'+tr+'-'+ev,'rollout',ev=='tt')
        print('DONE',tr,ev,rows[-1],flush=True)
        if ev=='tt':report['runtime_fallback_ops_seen']=metrics.executed_fallback_ops();save()
    return report
