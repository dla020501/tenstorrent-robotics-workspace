"""Bounded full-parameter VQ training with native math and host state storage.

The CPU optimizer is an independent test oracle, never the training path.
A volatile anonymous-RAM checkpoint avoids filling the shared root disk.
Original cross-backend VJP/task-quality qualifications remain open.
"""
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from tenstorrent.offloaded_adamw import OffloadedAdamW
from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner
from tenstorrent.verify_fusion_device import device_handles


class Progress:
    def __init__(self,report,path):
        self.report=report;self.path=path;self.last=0

    def update(self,stage,done=0,total=0):
        self.report['stage']=stage
        self.report['progress']={'done':done,'total':total}
        if done==total or time.monotonic()-self.last>5:
            self.path.write_text(json.dumps(self.report,indent=2));self.last=time.monotonic()


class UpdateOracle:
    def __init__(self,store,record):
        self.store=store;self.record=record
        self.ready=False
        if store.gradients:self.initialize()

    def initialize(self):
        store,record=self.store,self.record
        squared=0.0;nonzero=0
        for name,gradient in store.gradients.items():
            value=ttnn.to_torch(gradient).float()
            assert bool(torch.isfinite(value).all()),name
            nonzero+=int(bool(value.any()))
            squared+=float(value.double().square().sum())
        self.norm=math.sqrt(squared)
        self.coefficient=min(1.0,store.max_norm/(self.norm+1e-6))
        record['gradient_norm_fp64']=self.norm
        record['nonzero_gradient_tensors']=nonzero
        record['optimizer_max_abs']={field:0.0 for field in ['master_weights','exp_avg','exp_avg_sq']}
        record['clip_max_abs']=0.0
        record['checked_updates']=0
        self.ready=True

    def observe(self,phase,name,p,optimizer):
        if not self.ready:self.initialize()
        state=optimizer.get_state_dict()
        if phase=='before':
            master=ttnn.to_torch(state['master_weights'][name].get_value(ttml.autograd.PreferredPrecision.NATIVE))
            self.reference=master.clone().requires_grad_()
            self.cpu=torch.optim.AdamW([self.reference],lr=self.store.lr,betas=(0.9,0.999),eps=1e-8,weight_decay=self.store.weight_decay[name],foreach=False)
            self.cpu.state[self.reference]={'step':torch.tensor(float(state['steps'])),
                'exp_avg':ttnn.to_torch(state['exp_avg'][name].get_value(ttml.autograd.PreferredPrecision.NATIVE)).clone(),
                'exp_avg_sq':ttnn.to_torch(state['exp_avg_sq'][name].get_value(ttml.autograd.PreferredPrecision.NATIVE)).clone()}
            expected=ttnn.to_torch(self.store.gradients[name]).float()*self.coefficient
            actual=ttnn.to_torch(p.get_grad()).float()
            torch.testing.assert_close(actual,expected,atol=2e-7,rtol=2e-5)
            self.record['clip_max_abs']=max(self.record['clip_max_abs'],float((actual-expected).abs().max()))
            self.reference.grad=expected
            self.cpu.step()
        else:
            for field,target in [('master_weights',self.reference.detach()),('exp_avg',self.cpu.state[self.reference]['exp_avg']),
                                 ('exp_avg_sq',self.cpu.state[self.reference]['exp_avg_sq'])]:
                actual=ttnn.to_torch(state[field][name].get_value(ttml.autograd.PreferredPrecision.NATIVE))
                torch.testing.assert_close(actual,target,atol=2e-7 if field=='master_weights' else 2e-6,rtol=5e-4)
                self.record['optimizer_max_abs'][field]=max(self.record['optimizer_max_abs'][field],float((actual-target).abs().max()))
            master=ttnn.to_torch(state['master_weights'][name].get_value(ttml.autograd.PreferredPrecision.NATIVE))
            visible=ttnn.to_torch(p.get_value(ttml.autograd.PreferredPrecision.NATIVE))
            expected=master.to(visible.dtype)
            assert torch.equal(visible.view(torch.uint8),expected.view(torch.uint8)),name
            self.record['checked_updates']+=1
            del self.cpu,self.reference


def fingerprint(store,progress):
    groups={'model':store.parameters};state=store.get_state_dict()
    scalars={}
    for name,value in state.items():
        if isinstance(value,ttml.NamedParameters):groups['optimizer.'+name]=value
        else:scalars[name]=value
    result={'optimizer_scalars':scalars,'tensors':{}}
    for group,values in groups.items():
        for name,value in values.items():
            native=value.get_value(ttml.autograd.PreferredPrecision.NATIVE)
            array=ttnn.to_torch(native).contiguous().view(torch.uint8).numpy()
            result['tensors'][group+':'+name]={'shape':list(native.shape),'dtype':str(native.dtype),
                'sha256':hashlib.sha256(memoryview(array)).hexdigest()}
            progress.update('fingerprinting',len(result['tensors']),len(store.parameters)*4)
    return result


def run(resume=False,checkpoint_fd=None):
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/full_vq_offload_device');root.mkdir(exist_ok=True)
    result=root/('resume_result.json' if resume else 'result.json')
    paths=[Path('tenstorrent')/name for name in ['verify_full_vq_offload_device.py','offloaded_adamw.py',
        'ttml_qwen_conditioner.py','ttml_qwen_language.py','ttml_qwen_vision.py','ttml_ops.py','ttml_linear.py',
        'clip_grad.py','sfpu_rms.py','sfpu_swiglu.py','qwen_metadata.py']]
    paths+=list(Path('tenstorrent/kernels').glob('clip_grad_*.cpp'))
    paths+=[Path('/workspace/repos/tt-metal/tt-train/sources/ttml/optimizers/adamw_full_precision.cpp')]
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'resume_process':resume,'restricted_pci_device':5,
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'training_config':{'lr':1e-5,'weight_decay':0.01,'betas':[0.9,0.999],'epsilon':1e-8,'max_norm':1.0,
            'objective':'original VQ teacher-forced action-token causal cross entropy','batch':1,'lora':False},
        'original_cpu_gradient_gates_waived':False,'checkpoint_storage':'volatile anonymous RAM, not power-loss durable',
        'steps':[]}
    progress=Progress(report,result);progress.update('loading pinned model and real sample')
    source=Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    weights={}
    for shard in sorted(set(index.values())):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():weights[name]=stream.get_tensor(name)
    cfg=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    sample=torch.load(root.parent/'vq_training_inputs/evidence.pt',weights_only=True)['samples'][0]
    report['sample_key']=sample['key']
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        progress.update('staging all native VQ weights')
        model=TTMLQwenConditioner(cfg,weights)
        count=sum(math.prod(p.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape) for p in model.parameters.values())
        assert count==8292166656 and len(model.parameters)==729
        report['trainable_parameters']=count;report['trainable_tensors']=len(model.parameters)
        store=OffloadedAdamW(model.parameters,lr=1e-5,max_norm=1.0,progress=progress.update)
        model.enable_full_training(store)
        del weights;gc.collect()
        if resume:
            parent=json.loads((root/'result.json').read_text())
            assert parent['execution_completed']
            # Handoff/reporting may evolve without changing learned arithmetic.
            harness='tenstorrent/verify_full_vq_offload_device.py'
            assert {k:v for k,v in parent['source_sha256'].items() if k!=harness}=={k:v for k,v in report['source_sha256'].items() if k!=harness}
            report['parent_harness_sha256']=parent['source_sha256'][harness]
            with os.fdopen(os.dup(checkpoint_fd),'rb') as stream:
                stream.seek(0);header=store.load(stream)
            assert header=={'step':1,'source_sha256':parent['source_sha256'],'sample_key':sample['key']}
            report['restored_step']=store.steps
        for step in ([1] if resume else [0,1]):
            store.begin();context.reset_graph()
            progress.update(f'full VQ forward step {step+1}')
            hidden,_,_,length=model.forward(sample['inputs'])
            loss,_=model.language.causal_loss(hidden,sample['inputs']['labels'])
            scalar=float(loss.to_numpy(ttnn.float32).reshape(-1)[0]);assert math.isfinite(scalar)
            if step==0:assert abs(scalar-3.683144569)<0.05,scalar
            record={'step':step+1,'loss':scalar,'tokens':length};report['steps'].append(record)
            progress.update(f'full VQ backward step {step+1}')
            loss.backward(False);store.finish_backward()
            record['captured_gradient_tensors']=len(store.gradients)
            record['all_device_parameter_gradients_cleared']=all(not p.is_grad_initialized() for p in model.parameters.values())
            context.reset_graph();model.language.trace.clear();model.vision.trace.clear();del hidden,loss;gc.collect()
            if resume:
                # Exact complete-state replay also qualifies the production
                # update without the parent's expensive CPU test observer.
                progress.update('native update without CPU optimizer oracle')
                norm=store.step()
            else:
                progress.update('independent FP64 norm and CPU update oracle')
                oracle=UpdateOracle(store,record)
                norm=store.step(observer=oracle.observe)
                torch.testing.assert_close(torch.tensor(norm,dtype=torch.float64),torch.tensor(oracle.norm,dtype=torch.float64),atol=1e-7,rtol=5e-6)
                assert record['checked_updates']==729
                assert record['optimizer_max_abs']['master_weights']<=5e-7
                assert record['optimizer_max_abs']['exp_avg']<=1e-7
                assert record['optimizer_max_abs']['exp_avg_sq']<=1e-9
                del oracle
            record['gradient_norm']=norm
            store.gradients.clear();gc.collect()
            if step==0:
                progress.update('creating anonymous RAM checkpoint')
                if checkpoint_fd is None:checkpoint_fd=os.memfd_create('rdt2-full-vq-step1',os.MFD_CLOEXEC)
                with os.fdopen(os.dup(checkpoint_fd),'wb') as stream:
                    store.save(stream,{'step':1,'source_sha256':report['source_sha256'],'sample_key':sample['key']})
                report['checkpoint_bytes']=os.fstat(checkpoint_fd).st_size
            progress.update(f'completed update {step+1}')
        report['fingerprint']=fingerprint(store,progress)
        assert len(report['fingerprint']['tensors'])==2916
        if resume:
            assert all(value==parent['steps'][1][key] for key,value in report['steps'][0].items())
            assert report['fingerprint']==parent['fingerprint']
            report['cpu_optimizer_oracle_executed']=False
            report['fresh_process_exact']=True;report['functional_full_parameter_training_passed']=True
        else:
            assert report['steps'][1]['loss']<report['steps'][0]['loss'],report['steps']
            report['functional_two_updates_passed']=True
        report['execution_completed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh()
        report['device_session_seconds']=time.monotonic()-start
        report['closed_device_files']=device_handles()
        progress.update('device closed')
    return checkpoint_fd,report


def main(resume=False,checkpoint_fd=None):
    if not resume:
        os.execv(sys.executable,[sys.executable,'-m','tenstorrent.verify_full_vq_offload_replay'])
    checkpoint_fd,report=run(resume,checkpoint_fd)
    gc.collect()
    print(json.dumps({key:value for key,value in report.items() if key!='fingerprint'},indent=2))


if __name__=='__main__':main()
