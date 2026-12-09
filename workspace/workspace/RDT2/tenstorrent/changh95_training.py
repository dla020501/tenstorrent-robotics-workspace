"""Frozen changh95 vision/prefix forward and differentiable TTML flow-matching expert."""
import torch
import ttnn
import ttml
from tt_rdt2.tt.model import RDT2FMTT
from tenstorrent.official_recipe_fm import OfficialRecipeFMExpert


class PortFMTrainer:
    def __init__(self, device, dirs, config, initial_weights):
        self.device = device
        self.port = RDT2FMTT(device, stages=('vision', 'prefix'), vlm_dir=dirs['vlm'],
                             normalizer_dir=dirs['normalizer'], processor_dir=dirs['processor'])
        self.expert = OfficialRecipeFMExpert(config, initial_weights)

    def loss(self, images, instruction, state, target, noise, timestep):
        # 공개 prefix의 RoPE 적용 K와 V를 같은 칩의 FM 역전파 그래프에 연결한다.
        port = self.port
        host = port.host_inputs(images, instruction, state, noise)
        port.write_inputs(host)
        bucket = host['bucket']
        port.prefix.select(bucket)
        inputs = port.inputs[bucket]
        image_features = port.vision.forward(inputs['pix'])
        keys, values = port.prefix.forward(inputs['ids'], image_features)
        cache = [(ttml.autograd.create_tensor(k, False), ttml.autograd.create_tensor(v, False))
                 for k, v in zip(keys, values, strict=True)]
        assert len(cache) == self.expert.depth == 14

        # 공개 엔진의 additive mask를 학습 expert가 받는 1/0 마스크로 변환한다.
        mask = torch.isfinite(host['mask']).float()
        cross = ttml.autograd.Tensor.from_numpy(mask.numpy(), ttnn.TILE_LAYOUT, ttnn.float32)
        cross.set_requires_grad(False)
        native = []
        for tensor in (torch.as_tensor(state).reshape(1,1,1,20), target.reshape(1,1,24,20),
                       noise.reshape(1,1,24,20)):
            value = ttml.autograd.Tensor.from_numpy(tensor.float().numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16)
            value.set_requires_grad(False)
            native.append(value)
        t = ttnn.from_torch(timestep.reshape(1,1,1,1), dtype=ttnn.float32,
                            layout=ttnn.TILE_LAYOUT, device=self.device)
        return self.expert.loss(*native, t, cache, cross)
