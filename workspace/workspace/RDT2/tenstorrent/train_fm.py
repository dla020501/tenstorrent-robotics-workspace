"""Native fixed-robot FM training over real shards, with resumable FP32 batches.

The conditioner is frozen, matching rdt/train.py. Batch samples run sequentially
through the batch-one kernels; the FM expert defaults to FP32 and its gradients
accumulate in FP32 on NPU before clipping and one optimizer update. The frozen
conditioner remains BF16. This is not a vectorized batch kernel. Historical
BF16 cross-backend gradient failures remain separate from FP32 qualification.
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
import ttml.checkpointing as checkpointing
from safetensors import safe_open
from transformers import AutoProcessor,Qwen2_5_VLConfig
from ttml.common.utils import no_grad
from models.normalizer import LinearNormalizer
from rdt.dataset import collate_fn
from tenstorrent.clip_grad import Fp32ClipGradNorm
from tenstorrent.gradient_accum import Fp32GradientAccumulator
from tenstorrent.lr_schedule import CosineWarmup
from tenstorrent.shard_data import RobotShardStream
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner


def sample_flow_inputs(device,ordinal,seed_base=20261105,dtype=ttnn.bfloat16):
    seed=seed_base+2*ordinal
    assert isinstance(ordinal,int) and ordinal>=0 and seed+1<2**32
    noise=ttml.autograd.create_tensor(ttnn.randn((1,1,24,20),device,dtype=dtype,seed=seed),False)
    # The first coordinate of LogisticNormal(0,1) is sigmoid(z), z ~ N(0,1).
    timestep=ttnn.sigmoid(ttnn.randn((1,1,1,1),device,dtype=ttnn.float32,seed=seed+1))
    return noise,timestep


class NativeFMTrainer:
    def __init__(self,batch_size=64,learning_rate=1e-4,total_steps=1000000,schedule='constant',warmup_steps=0,dtype=ttnn.float32):
        assert isinstance(batch_size,int) and batch_size>0 and total_steps>0
        assert dtype in (ttnn.bfloat16,ttnn.float32)
        self.dtype=dtype
        assert schedule in ['constant','cosine'] and (schedule!='constant' or warmup_steps==0)
        self.run_config={'batch_size':batch_size,'learning_rate':learning_rate,'total_steps':total_steps,
            'schedule':schedule,'warmup_steps':warmup_steps,'max_grad_norm':1.0,'weight_decay':0.01,
            'betas':[0.9,0.999],'epsilon':1e-8,'seed':20261105,'image_augmentation':False,
            'fm_dtype':str(dtype),'gradient_accumulation':f'FP32 mean of sequential batch-one {dtype} VJPs'}
        assets=Path('/data/s2/minseok/rdt2-assets')
        self.data=RobotShardStream(sorted((assets/'bimanual_ur5e/shards').glob('shard-*.tar')),
                                  assets/'bimanual_ur5e/instructions.json',self.run_config['seed'])
        self.processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
        normalizer_path=assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt'
        with torch.serialization.safe_globals([torch.nn.ParameterDict]):
            normalizer=torch.load(normalizer_path,weights_only=True,map_location='cpu')
        self.normalizer=LinearNormalizer();self.normalizer.params_dict=normalizer;self.normalizer.requires_grad_(False)
        source=assets/'rdt2_vq'
        cfg=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
        index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
        weights={};asset_sha256={}
        for shard in sorted(set(index.values())):
            with (source/shard).open('rb') as stream:asset_sha256[str(source/shard)]=hashlib.file_digest(stream,'sha256').hexdigest()
            with safe_open(source/shard,framework='pt',device='cpu') as stream:
                for name in stream.keys():weights[name]=stream.get_tensor(name)
        assert set(weights)==set(index)
        self.conditioner=TTMLQwenConditioner(cfg,weights)
        for component in [self.conditioner.vision,self.conditioner.language]:
            for parameter in component.parameters.values():parameter.set_requires_grad(False)
        source=Path('outputs/tenstorrent/checkpoint')
        metadata=json.loads((source/'source.json').read_text())
        fm_path=Path((source/'weights_path.txt').read_text().strip())
        fm_weights=torch.load(fm_path,weights_only=True,mmap=True,map_location='cpu')
        asset_files=[normalizer_path,fm_path,source/'source.json',assets/'rdt2_vq/config.json',assets/'rdt2_vq/model.safetensors.index.json',
                     *sorted(p for p in (assets/'qwen_processor').iterdir() if p.is_file())]
        for path in asset_files:
            with path.open('rb') as stream:asset_sha256[str(path)]=hashlib.file_digest(stream,'sha256').hexdigest()
        self.expert=TTMLFMExpert(metadata['config'],fm_weights,dtype=dtype)
        self.parameters=ttml.NamedParameters()
        unused={f'model.blocks.{i}.{suffix}' for i in range(14)
                for suffix in ['cond_norm.weight','cross_attn.wkv.weight','cross_attn.norm_k.weight']}
        for name,p in self.expert.parameters.items():
            if name not in unused:self.parameters[name]=p
        assert len(self.parameters)==250 and len(self.expert.parameters)==292
        self.optimizer=ttml.optimizers.AdamWFullPrecision(self.parameters,
            ttml.optimizers.AdamWFullPrecisionConfig.make(lr=learning_rate,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=0.01))
        self.scheduler=CosineWarmup(self.optimizer,learning_rate,warmup_steps,total_steps) if schedule=='cosine' else None
        self.accumulator=Fp32GradientAccumulator(self.parameters)
        self.clip=Fp32ClipGradNorm(self.parameters,1.0)
        self.completed_steps=0
        self.versions={'torch':torch.__version__,'python':sys.version,'fm_revision':metadata['revision'],'asset_sha256':asset_sha256}
        files=[Path('tenstorrent')/name for name in ['train_fm.py','shard_data.py','gradient_accum.py','clip_grad.py','lr_schedule.py',
            'ttml_fm.py','resident_expert.py','resident_block.py','projected_attention.py','modulated_ffn.py','resident_program.py',
            'ttml_qwen_conditioner.py','ttml_qwen_language.py','ttml_qwen_vision.py','ttml_ops.py','ttml_linear.py',
            'sfpu_linear.py','sfpu_rms.py','sfpu_swiglu.py','native_program.py','checkpoint_layout.py','qwen_metadata.py']]
        files += sorted(Path('tenstorrent/kernels').glob('*.cpp'))+sorted(Path('tenstorrent/kernels').glob('*.hpp'))
        files += [Path('rdt/dataset.py'),*sorted(Path('models/normalizer').glob('*.py')),
                  *sorted(Path('outputs/tenstorrent/fusion_compile').glob('*.json'))]
        self.source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    def step(self):
        assert self.completed_steps<self.run_config['total_steps']
        indices=self.data.indices(self.run_config['batch_size'])
        self.accumulator.reset()
        context=ttml.autograd.AutoContext.get_instance();device=context.get_device()
        record={'step':self.completed_steps+1,'keys':[],'sample_ordinals':[],'micro_losses':[],'learning_rate':self.optimizer.get_lr()}
        for micro,index in enumerate(indices):
            self.optimizer.zero_grad();context.reset_graph()
            sample=self.data[index]
            batch=collate_fn([sample],self.processor,self.data.instructions,image_corruption=False,state_dim=20)
            raw=dict(batch['vision_language_model_inputs'])
            actions=self.normalizer['action'].normalize(batch['actions'])
            state=ttml.autograd.Tensor.from_numpy(batch['states'].float().reshape(1,1,1,20).numpy(),ttnn.TILE_LAYOUT,self.dtype)
            target=ttml.autograd.Tensor.from_numpy(actions.float().reshape(1,1,24,20).numpy(),ttnn.TILE_LAYOUT,self.dtype)
            ordinal=self.data.consumed+micro
            noise,timestep=sample_flow_inputs(device,ordinal,self.run_config['seed'],self.dtype)
            with no_grad():
                _,cache,_,length=self.conditioner.forward(raw)
            # SDK custom outputs retain requires_grad=True under no_grad.
            # Explicit native aliases prevent needless adjoints for frozen KV.
            selected=[tuple(ttml.autograd.create_tensor(ttnn.typecast(value.get_value(ttml.autograd.PreferredPrecision.NATIVE),self.dtype),False)
                            for value in cache[i]) for i in self.expert.config['selected_layers']]
            assert all(not value.get_requires_grad() for pair in selected for value in pair)
            self.conditioner.vision.trace.clear();self.conditioner.language.trace.clear()
            padded=selected[0][0].get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[-2]
            mask_cpu=torch.nn.functional.pad(raw['attention_mask'].float(),(0,padded-length)).reshape(1,1,1,padded).expand(1,1,32,padded).contiguous()
            mask=ttml.autograd.Tensor.from_numpy(mask_cpu.numpy(),ttnn.TILE_LAYOUT,self.dtype)
            loss=self.expert.loss(state,target,noise,timestep,selected,mask)
            scalar=float(loss.to_numpy(ttnn.float32).reshape(-1)[0]);assert math.isfinite(scalar)
            loss.backward(False)
            assert all(p.is_grad_initialized() for p in self.parameters.values())
            self.accumulator.add()
            record['keys'].append(sample['key']);record['sample_ordinals'].append(ordinal);record['micro_losses'].append(scalar)
            context.reset_graph();self.expert.trace.clear()
        self.accumulator.finish()
        norm=float(ttnn.to_torch(self.clip()).reshape(-1)[0]);assert math.isfinite(norm)
        self.optimizer.step()
        if self.scheduler is not None:self.scheduler.step()
        self.completed_steps+=1;self.data.commit(len(indices))
        record.update(loss=sum(record['micro_losses'])/len(indices),gradient_norm=norm,
            next_learning_rate=self.optimizer.get_lr(),consumed_samples=self.data.consumed,
            accumulation_programs=len(indices)+1,clipping_programs=3)
        return record

    def save(self,path):
        assert self.data.consumed==self.completed_steps*self.run_config['batch_size']
        assert self.completed_steps==self.optimizer.get_state_dict()['steps']
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        header={'completed_steps':self.completed_steps,'data':self.data.state_dict(),'run_config':self.run_config,
            'scheduler':self.scheduler.state_dict() if self.scheduler is not None else None,
            'versions':self.versions,'source_sha256':self.source_sha256}
        checkpointing.save_checkpoint(str(path),model_params=self.expert.parameters,optimizer=self.optimizer,header=header)

    def load(self,path):
        header=checkpointing.read_header(str(path))
        assert header['run_config']==self.run_config and header['versions']==self.versions
        assert header['source_sha256']==self.source_sha256
        self.data.load_state_dict(header['data']);self.completed_steps=header['completed_steps']
        checkpointing.load_checkpoint(str(path),model_params=self.expert.parameters,optimizer=self.optimizer)
        assert self.data.consumed==self.completed_steps*self.run_config['batch_size']
        assert self.optimizer.get_state_dict()['steps']==self.completed_steps
        if self.scheduler is not None:self.scheduler.load_state_dict(header['scheduler'])
        else:assert header['scheduler'] is None


def main():
    torch.set_num_threads(4)
    output=Path('/data/s2/minseok/rdt2-assets/training/fm')
    checkpoint=output/'latest.checkpoint'
    context=ttml.autograd.AutoContext.get_instance()
    context.open_device([1,1],[0])
    try:
        opened={os.readlink(fd) for fd in Path('/proc/self/fd').iterdir() if fd.exists() and os.readlink(fd).startswith('/dev/tenstorrent/')}
        assert opened=={'/dev/tenstorrent/5'},opened
        trainer=NativeFMTrainer()
        if checkpoint.exists():trainer.load(checkpoint)
        while trainer.completed_steps<trainer.run_config['total_steps']:
            record=trainer.step();print(json.dumps(record),flush=True)
            if trainer.completed_steps%5000==0:trainer.save(checkpoint)
        trainer.save(checkpoint)
        torch.save(trainer.expert.export_checkpoint(),output/'weights.pt')
    finally:
        context.reset_graph();ttml.close_device_mesh()


if __name__=='__main__':main()
