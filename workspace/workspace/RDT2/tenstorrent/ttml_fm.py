"""Native BF16/FP32 TTML RDT2 FM expert, including autograd and checkpoint layout.

Initial path: batch one, precomputed per-layer Qwen KV, no image branch.
No device is opened here. CPU weights/constants are transferred only during
construction; forward and the registered backward functions stay on device.
RMS/SiLU use native FP32 intermediates with BF16 boundaries. Cross-attention
also retains FP32 intermediates. Full-model numerical qualification remains
open; see PORTING.md and the preserved per-attempt gradient evidence.
"""
import math
from pathlib import Path

import torch
import ttnn
import ttml
from ttml.common.utils import no_grad

from tenstorrent.checkpoint_layout import to_ttml_layout, from_ttml_layout
from tenstorrent.native_program import NativeProgram
from tenstorrent.projected_attention import ProjectedSelfAttention,ProjectedCrossAttention
from tenstorrent.ttml_linear import DirectLinear
from tenstorrent.sfpu_gated_residual import FusedGatedResidual
from tenstorrent.modulated_ffn import ModulatedFFN
from tenstorrent.resident_block import ResidentBlockStack
from tenstorrent.resident_expert import ResidentExpert,sample_action
from tenstorrent.ttml_ops import Slice, Pad, Concat, Chunk, ConditionFork, AddScalar, FlowMix, FlowTarget, PreciseSiLU, PreciseRMS, PreciseGain, PreciseShift, Float32MSE


class TTMLFMExpert:
    def __init__(self, config, checkpoint, dtype=ttnn.bfloat16):
        assert dtype in (ttnn.bfloat16,ttnn.float32)
        self.dtype=dtype
        assert config.get('img_pos_emb_config') is None
        assert config['act_adaptor'] == config['state_adaptor'] == 'mlp3x_silu'
        assert config['rdt']['use_flash_attn']
        assert config['rdt']['norm_eps']==1e-5
        self.config = config
        self.width = config['rdt']['hidden_size']
        self.heads = config['rdt']['num_heads']
        self.kv_heads = config['rdt']['num_kv_heads']
        self.head_dim = self.width // self.heads
        self.depth = config['rdt']['depth']
        self.tokens = config['pred_horizon'] + config['rdt']['num_register_tokens']
        self.padded_tokens = 32 * math.ceil(self.tokens / 32)
        self.parameters = ttml.NamedParameters()
        self.gated_residual_programs = {}
        self.ffn_programs = {}
        self.block_programs = {}
        self.expert_programs = {}
        self.sampler_plans = {}
        program_root = Path('outputs/tenstorrent/fusion_compile')
        self.loss_programs = {'forward': NativeProgram(program_root / 'flow_mse_forward.json'),
                              'backward': NativeProgram(program_root / 'flow_mse_backward.json')}
        self.attention_programs = {}
        self.norm_programs = {(rows, width): tuple(NativeProgram(program_root / f'{kernel}_{rows}_{width}.json')
                               for kernel in ['bf16_rms_forward', 'bf16_rms_backward'])
                              for rows, width in [(32, 1024), (256, 128), (128, 128)]}
        self.gain_programs = {shape: NativeProgram(program_root / f'bf16_column_sum_{shape[0]}_{shape[1]}.json')
                              for shape in [*self.norm_programs,(32,32),(32,4096)]}
        self.silu_programs = {width: tuple(NativeProgram(program_root / f'{kernel}_32_{width}.json')
                              for kernel in ['bf16_silu_forward', 'bf16_silu_backward'])
                             for width in sorted({self.width, 2 * self.width,
                                 checkpoint['model.final_layer.ffn.fc1.weight'].shape[0]})}
        self.original_shapes = {}
        for name, value in checkpoint.items():
            native = to_ttml_layout(name, value, self.kv_heads, self.head_dim)
            tensor = ttml.autograd.Tensor.from_numpy(native.float().numpy(), ttnn.TILE_LAYOUT, dtype)
            tensor.set_requires_grad(True)
            self.parameters[name] = tensor
            self.original_shapes[name] = tuple(value.shape)
        device = ttml.autograd.AutoContext.get_instance().get_device()
        self.expert_ones=ttnn.ones((1,1,32,4096),dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device)
        self.block_ones=ttnn.ones((1,1,32,2048),dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device)
        frequencies = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
        self.frequencies = ttnn.from_torch(frequencies.reshape(1, 1, 1, 128), dtype=ttnn.float32,
                                          layout=ttnn.TILE_LAYOUT, device=device)
        steps=config['noise_scheduler']['num_inference_timesteps']
        assert isinstance(steps,int) and steps>0
        self.sampling_embeddings=[]
        time=ttnn.zeros((1,1,1,1),dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device)
        for _ in range(steps):
            phase=ttnn.multiply(ttnn.typecast(time,ttnn.float32),self.frequencies)
            features=ttnn.typecast(ttnn.concat([ttnn.cos(phase),ttnn.sin(phase)],dim=3),dtype)
            self.sampling_embeddings.append(ttml.autograd.create_tensor(features,False))
            time=ttnn.add(time,1.0/steps,**({'fast_and_approximate_mode':False} if dtype==ttnn.bfloat16 else {}))
        self.sampling_step=ttnn.full((1,1,32,32),1.0/steps,dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device)
        mask = torch.zeros(1, 1, self.padded_tokens, self.padded_tokens)
        mask[..., :self.tokens] = 1.0
        self.self_mask = ttml.autograd.Tensor.from_numpy(mask.numpy(), ttnn.TILE_LAYOUT, dtype)
        self.trace = {}

    def linear(self, x, prefix):
        bias = self.parameters[prefix + '.bias'] if prefix + '.bias' in self.parameters else None
        return DirectLinear.apply(x,self.parameters[prefix + '.weight'],bias,self.gain_programs)

    def adaptor(self, x, prefix):
        x = self.linear(x, prefix + '.0')
        x = self.linear(PreciseSiLU.apply(x, self.silu_programs), prefix + '.2')
        return self.linear(PreciseSiLU.apply(x, self.silu_programs), prefix + '.4')

    def norm(self, x, prefix):
        # Upstream rounds x / RMS(x) to BF16 *before* multiplying the gain.
        # Using the learned gain inside a fused RMS kernel removes that round.
        assert self.config['rdt']['norm_eps'] == 1e-5
        normalized = PreciseRMS.apply(x, self.norm_programs)
        return PreciseGain.apply(normalized, self.parameters[prefix + '.weight'], self.gain_programs)

    def modulate(self, x, prefix, shift, scale):
        scaled = PreciseGain.apply(self.norm(x, prefix), AddScalar.apply(scale, 1.0), self.gain_programs)
        return PreciseShift.apply(scaled, shift, self.gain_programs)

    def attention(self, x, prefix, cache, cross_mask):
        if cache is None:
            return ProjectedSelfAttention.apply(x,self.parameters[prefix+'.wq.weight'],
                self.parameters[prefix+'.wkv.weight'],self.parameters[prefix+'.norm_q.weight'],
                self.parameters[prefix+'.norm_k.weight'],self.parameters[prefix+'.wo.weight'],
                self.self_mask,self.attention_programs)
        return ProjectedCrossAttention.apply(x,self.parameters[prefix+'.wq.weight'],
            self.parameters[prefix+'.norm_q.weight'],self.parameters[prefix+'.wo.weight'],
            *cache,cross_mask,self.attention_programs)

    def predict_velocity(self, state, noisy_action, timestep, cache, cross_mask):
        assert len(cache) == self.depth
        assert list(state.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape) == [1, 1, 1, self.config['state_dim']]
        assert list(noisy_action.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape) == [1, 1, self.config['pred_horizon'], self.config['action_dim']]
        assert list(timestep.shape) == [1, 1, 1, 1]
        phase = ttnn.multiply(timestep, self.frequencies)
        embedding = ttnn.typecast(ttnn.concat([ttnn.cos(phase), ttnn.sin(phase)], dim=3), self.dtype)
        embedding = ttml.autograd.create_tensor(embedding, False)
        self.trace={}
        names=[name for name,_ in self.parameters.items()]
        prediction=ResidentExpert.apply(state,noisy_action,embedding,self.self_mask,cross_mask,
            self.expert_ones,self.block_ones,self.expert_programs,self.trace,names,
            *[value for pair in cache for value in pair],*[self.parameters[name] for name in names])
        self.trace['prediction']=prediction
        return prediction

    def loss(self, state, actions, noise, timestep, cache, cross_mask):
        # Noise/timestep sampling are explicit inputs for deterministic parity.
        noisy = FlowMix.apply(actions, noise, timestep)
        prediction = self.predict_velocity(state, noisy, timestep, cache, cross_mask)
        target = FlowTarget.apply(actions,noise)
        self.trace['loss_target'] = target
        return Float32MSE.apply(prediction, target, self.loss_programs)

    def predict_action(self, state, noise, cache, cross_mask):
        """Native Euler sampling from explicit noise; no host math or RNG."""
        self.trace={}
        names=[name for name,_ in self.parameters.items()]
        with no_grad():
            return sample_action(state,noise,self.sampling_embeddings,self.self_mask,cross_mask,
                self.expert_ones,self.block_ones,self.sampling_step,self.expert_programs,self.sampler_plans,self.trace,names,
                *[value for pair in cache for value in pair],*[self.parameters[name] for name in names])

    def export_checkpoint(self):
        # Explicit serialization boundary; forward/backward never calls this.
        return {name: from_ttml_layout(name, torch.from_numpy(value.to_numpy(ttnn.float32)),
                                      self.original_shapes[name], self.kv_heads, self.head_dim)
                for name, value in self.parameters.items()}
