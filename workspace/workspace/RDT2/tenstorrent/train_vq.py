"""Full-parameter VQ shard training with native weighted FP32 microbatches.

All learned forward/backward/accumulation/clipping/update arithmetic runs on
PCI 5. Host RAM stores gradients and FP32 optimizer states. Raw input collation
uses the unchanged original VQ collator. Checkpoint streams include data order,
schedule, recipe, assets and implementation manifests.
"""
import gc
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
from safetensors import safe_open
from transformers import AutoProcessor,Qwen2_5_VLConfig
from tenstorrent.lr_schedule import CosineWarmup
from tenstorrent.shard_data import RobotShardStream
from tenstorrent.vq_data import original_vq_collator


class NativeVQTrainer:
    def __init__(self,batch_size=64,learning_rate=1e-5,total_steps=10000,warmup_steps=500,progress=None,vision_dtype='float32',language_compute_dtype='float32'):
        import ttnn
        import ttml
        from tenstorrent.offloaded_adamw import OffloadedAdamW
        from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner
        assert isinstance(batch_size,int) and batch_size>0 and 0<=warmup_steps<total_steps
        assert vision_dtype in ('float32','bfloat16')
        assert language_compute_dtype in ('float32','bfloat16')
        self.vision_dtype=vision_dtype
        self.language_compute_dtype=language_compute_dtype
        self.run_config={'batch_size':batch_size,'learning_rate':learning_rate,'total_steps':total_steps,
            'warmup_steps':warmup_steps,'schedule':'cosine','max_grad_norm':1.0,'weight_decay':0.01,
            'betas':[0.9,0.999],'epsilon':1e-8,'seed':20261105,'image_augmentation':False,'lora':False,
            'loss_reduction':'valid supervised token mean',
            'vision_dtype':vision_dtype,'language_dtype':'bfloat16',
            'language_compute_dtype':language_compute_dtype,
            'language_projection_backend':'bilateral decoder forward/dx; staged MLP dw; bilateral other dw; resident SFPU LM-head' if language_compute_dtype=='float32' else 'resident SFPU',
            'gradient_accumulation':'native FP32 token-weighted mean of sequential batch-one VJPs'}
        assets=Path('/data/s2/minseok/rdt2-assets')
        self.data=RobotShardStream(sorted((assets/'bimanual_ur5e/shards').glob('shard-*.tar')),
                                  assets/'bimanual_ur5e/instructions.json',self.run_config['seed'])
        self.processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
        self.processor.tokenizer.add_tokens(['<action>'],special_tokens=True)
        self.collate=original_vq_collator(self.processor,self.data.instructions)
        source=assets/'rdt2_vq';cfg=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
        index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
        grouping_path=Path('tenstorrent/vq_decay_groups.json')
        grouping=json.loads(grouping_path.read_text())
        assert grouping['config_sha256']==hashlib.sha256((source/'config.json').read_bytes()).hexdigest()
        assert grouping['index_sha256']==hashlib.sha256((source/'model.safetensors.index.json').read_bytes()).hexdigest()
        self.decay_names=set(grouping['decay']);no_decay=set(grouping['no_decay'])
        assert not self.decay_names&no_decay and self.decay_names|no_decay==set(index)
        self.run_config['weight_decay_policy']='Transformers 4.51.3 Trainer.get_decay_parameter_names'
        self.run_config['weight_decay_groups']={'decay':grouping['decay'],'no_decay':grouping['no_decay']}
        weights={};asset_sha256={}
        for shard in sorted(set(index.values())):
            with (source/shard).open('rb') as stream:asset_sha256[str(source/shard)]=hashlib.file_digest(stream,'sha256').hexdigest()
            with safe_open(source/shard,framework='pt',device='cpu') as stream:
                for name in stream.keys():weights[name]=stream.get_tensor(name)
        assert set(weights)==set(index)
        self.model=TTMLQwenConditioner(cfg,weights,vision_dtype=ttnn.float32 if vision_dtype=='float32' else ttnn.bfloat16,
            language_compute_dtype=ttnn.float32 if language_compute_dtype=='float32' else ttnn.bfloat16)
        del weights;gc.collect()
        self.parameters=self.model.parameters
        self.parameter_count=sum(math.prod(p.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape) for p in self.parameters.values())
        assert len(self.parameters)==729 and self.parameter_count==8292166656
        self.optimizer=OffloadedAdamW(self.parameters,learning_rate,1.0,progress,decay_names=self.decay_names)
        self.model.enable_full_training(self.optimizer)
        self.scheduler=CosineWarmup(self.optimizer,learning_rate,warmup_steps,total_steps)
        self.completed_steps=0;self.progress=progress
        asset_files=[source/'config.json',source/'model.safetensors.index.json',
                     *sorted(p for p in (assets/'qwen_processor').iterdir() if p.is_file())]
        for path in asset_files:
            with path.open('rb') as stream:asset_sha256[str(path)]=hashlib.file_digest(stream,'sha256').hexdigest()
        self.versions={'torch':torch.__version__,'python':sys.version,'asset_sha256':asset_sha256}
        files=[Path('tenstorrent')/name for name in ['train_vq.py','vq_data.py','shard_data.py','offloaded_adamw.py','clip_grad.py','lr_schedule.py',
            'ttml_qwen_conditioner.py','ttml_qwen_language.py','ttml_qwen_vision.py','ttml_ops.py','ttml_linear.py',
            'sfpu_linear.py','sfpu_rms.py','sfpu_swiglu.py','native_program.py','qwen_metadata.py',
            'vision_fp32.py','language_fp32.py','fp32_cross_entropy.py','split_matmul.py','fused_weight_gradient.py','matrix_linear.py','split_high_product.py','staged_bilateral_matmul.py','resident_program.py','resident_expert.py','resident_block.py','projected_attention.py','modulated_ffn.py']]
        files += sorted(Path('tenstorrent/kernels').glob('*.cpp'))+sorted(Path('tenstorrent/kernels').glob('*.hpp'))
        files += sorted(Path('tenstorrent/kernels/matrix_weight_gradient').glob('*.cpp'))
        files += sorted(Path('tenstorrent/kernels/staged_bilateral_matmul').glob('*.cpp'))
        files += [Path('train.py'),grouping_path,*sorted(Path('outputs/tenstorrent/fusion_compile').glob('*.json'))]
        sdk=Path('/workspace/repos/tt-metal/tt-train/sources/ttml')
        files += [sdk/'optimizers/adamw_full_precision.cpp',sdk/'models/common/transformer_common.hpp',sdk/'autograd/callback.cpp',
                  sdk/'metal/common/dataflow_utils.hpp',
                  Path('/workspace/state/rdt2/metal-build/tt-train/sources/ttml/_ttml.abi3.so'),
                  Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
        files += [sdk/'metal/ops/cross_entropy_bw/device'/name for name in [
            'cross_entropy_bw_program_factory.cpp','kernels/compute/cross_entropy_bw_kernel.cpp',
            'kernels/dataflow/reader_cross_entropy_bw_interleaved_start_id.cpp',
            'kernels/dataflow/writer_cross_entropy_bw_interleaved_start_id.cpp']]
        self.source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    def step(self,observer=None):
        import ttnn
        import ttml
        assert self.completed_steps<self.run_config['total_steps']
        indices=self.data.indices(self.run_config['batch_size'])
        prepared=[]
        for index in indices:
            sample=self.data[index];raw=dict(self.collate([sample]))
            count=int((raw['labels'][:,1:]!=-100).sum());assert count>0
            prepared.append((sample['key'],raw,count))
        self.optimizer.begin([count for _,_,count in prepared])
        context=ttml.autograd.AutoContext.get_instance()
        record={'step':self.completed_steps+1,'keys':[],'sample_ordinals':[],
            'micro_losses':[],'supervised_token_counts':[],'learning_rate':self.optimizer.get_lr()}
        for micro,(key,raw,count) in enumerate(prepared):
            context.reset_graph()
            if self.progress is not None:self.progress('microbatch forward',micro,len(prepared))
            hidden,cache,features,length=self.model.forward(raw)
            loss,logits=self.model.language.causal_loss(hidden,raw['labels'])
            scalar=float(loss.to_numpy(ttnn.float32).reshape(-1)[0]);assert math.isfinite(scalar)
            loss.backward(False);self.optimizer.finish_backward()
            assert self.optimizer.micro==micro+1
            record['keys'].append(key);record['sample_ordinals'].append(self.data.consumed+micro)
            record['micro_losses'].append(scalar);record['supervised_token_counts'].append(count)
            context.reset_graph();self.model.vision.trace.clear();self.model.language.trace.clear()
            del hidden,cache,features,loss,logits
        norm=self.optimizer.step(observer)
        self.scheduler.step();self.completed_steps+=1;self.data.commit(len(indices))
        record.update(loss=sum(loss*count for loss,count in zip(record['micro_losses'],record['supervised_token_counts']))/sum(record['supervised_token_counts']),
            gradient_norm=norm,next_learning_rate=self.optimizer.get_lr(),consumed_samples=self.data.consumed,
            gradient_tensors=len(self.optimizer.gradients),gradient_dtype=str(next(iter(self.optimizer.gradients.values())).dtype))
        self.optimizer.gradients.clear();gc.collect()
        return record

    def save(self,stream):
        assert self.data.consumed==self.completed_steps*self.run_config['batch_size']
        assert self.completed_steps==self.optimizer.get_state_dict()['steps']==self.scheduler.completed_steps
        header={'completed_steps':self.completed_steps,'data':self.data.state_dict(),'run_config':self.run_config,
                'scheduler':self.scheduler.state_dict(),'versions':self.versions,'source_sha256':self.source_sha256}
        self.optimizer.save(stream,header)

    def load(self,stream):
        start=stream.tell();record=pickle.load(stream);header=record['header']
        assert record['format']=='rdt2-offloaded-adamw-v1'
        assert header['run_config']==self.run_config and header['versions']==self.versions
        assert header['source_sha256']==self.source_sha256
        assert header['data']['consumed']==header['completed_steps']*self.run_config['batch_size']
        assert header['completed_steps']==header['scheduler']['completed_steps']==record['scalars']['steps']
        self.data.load_state_dict(header['data'])
        stream.seek(start);loaded_header=self.optimizer.load(stream)
        assert loaded_header==header
        self.completed_steps=header['completed_steps'];self.scheduler.load_state_dict(header['scheduler'])
        assert self.optimizer.get_state_dict()['lr']==self.optimizer.get_lr()
        assert self.optimizer.get_state_dict()['initial_lr']==self.optimizer.get_initial_lr()

    def export_checkpoint(self):
        import ttnn
        import ttml
        values={}
        for prefix,component in [('visual.',self.model.vision),('',self.model.language)]:
            for name,p in component.parameters.items():
                value=ttnn.to_torch(p.get_value(ttml.autograd.PreferredPrecision.NATIVE))
                values[prefix+name]=value.reshape(component.original_shapes[name]).contiguous()
        return values


def main():
    torch.set_num_threads(4)
    output=Path('/data/s2/minseok/rdt2-assets/training/vq');output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'latest.checkpoint'
    # An atomic replacement needs room for a complete new checkpoint while
    # the previous one stays intact. Check actual capacity before claiming PCI 5.
    # FP32 vision adds two bytes per visible vision parameter to the
    # BF16-visible / three-FP32-state checkpoint accounting.
    required=8292166656*14+676550144*2+16*1024*1024
    free=shutil.disk_usage(output).free
    assert free>=required,f'Full VQ checkpoint needs {required} free bytes at {output}; available {free}'
    import ttml
    context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0])
    try:
        handles={os.readlink(fd) for fd in Path('/proc/self/fd').iterdir() if fd.exists() and os.readlink(fd).startswith('/dev/tenstorrent/')}
        assert handles=={'/dev/tenstorrent/5'},handles
        trainer=NativeVQTrainer(language_compute_dtype='float32')
        if checkpoint.exists():
            with checkpoint.open('rb') as stream:trainer.load(stream)
        while trainer.completed_steps<trainer.run_config['total_steps']:
            record=trainer.step();print(json.dumps(record),flush=True)
            if trainer.completed_steps%1000==0 or trainer.completed_steps==trainer.run_config['total_steps']:
                assert shutil.disk_usage(output).free>=required
                temporary=checkpoint.with_name(checkpoint.name+'.tmp')
                with temporary.open('wb') as stream:
                    trainer.save(stream);stream.flush();os.fsync(stream.fileno())
                os.replace(temporary,checkpoint)
                directory=os.open(output,os.O_RDONLY|os.O_DIRECTORY);os.fsync(directory);os.close(directory)
        torch.save(trainer.export_checkpoint(),output/'weights.pt')
    finally:
        context.reset_graph();ttml.close_device_mesh()


if __name__=='__main__':main()
