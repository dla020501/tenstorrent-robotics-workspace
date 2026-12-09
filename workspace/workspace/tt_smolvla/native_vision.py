"""동결된 영상 인코더의 중간 계산을 NPU에 유지하는 실험용 실행 경로.

TT-Metal의 models/experimental/pi0/tt/ttnn_siglip.py에 있는
QKV 결합·헤드 분리·SDPA(스케일 내적 어텐션) 패턴을 참고했다.
행렬 입력은 FP32, SDPA 입력은 BF16을 사용하며 원본 가중치를 유지한다.
이 경로는 --native-vision으로 선택한다. 실제 영상·전체 손실·행동의 수치 비교가 필요하며,
기본 하이브리드 실행과 별도로 검증해야 한다.
"""
import time
from types import MethodType

import torch
from torch.nn import functional as F


class NativeFrozenVision:
    """학습하지 않는 영상 인코더의 가중치와 중간 연산을 NPU에 연결한다."""
    def __init__(self, expert, backend):
        """영상 인코더·연결층·원래 실행 함수를 보관하고 가중치 동결 여부를 확인한다."""
        self.expert = expert
        self.backend = backend
        self.tt = backend.tt
        self.vision = expert.get_vlm_model().vision_model
        self.connector = expert.get_vlm_model().connector
        self.original_embed = expert.embed_image
        self.constants = {}
        if any(p.requires_grad for p in self.vision.parameters()):
            raise ValueError("Native vision execution requires a fully frozen encoder")

    def constant(self, key, value, row=False):
        """bias·정규화 계수·위치 임베딩처럼 변하지 않는 텐서를 장치에 캐시한다."""
        if key not in self.constants:
            mapper = self.tt.ReplicateTensorToMesh(self.backend.device) if self.backend.num_devices > 1 else None
            self.constants[key] = self.tt.from_torch(
                value.detach().float().contiguous(), dtype=self.tt.float32,
                layout=self.tt.ROW_MAJOR_LAYOUT if row else self.tt.TILE_LAYOUT,
                device=self.backend.device, mesh_mapper=mapper)
        return self.constants[key]

    def close(self):
        """캐시된 상수 텐서의 NPU 메모리를 해제한다."""
        for tensor in self.constants.values():
            self.tt.deallocate(tensor)
        self.constants.clear()

    def __call__(self, image):
        """영상을 패치로 나누고 인코더와 연결층을 실행해 영상 토큰을 CPU로 반환한다."""
        if not self.backend.enabled:
            return self.original_embed(image)
        if image.requires_grad:
            raise ValueError("The frozen native vision path does not implement image gradients")
        expected = self.vision.config.image_size
        if tuple(image.shape[-2:]) != (expected, expected):
            raise ValueError("Native vision currently requires the checkpoint's full square image size")
        temporaries = []
        start = time.perf_counter()

        def keep(value):
            """이번 호출에서 만든 임시 장치 텐서를 정리 목록에 등록한다."""
            temporaries.append(value)
            return value

        def linear(value, module, name):
            """NPU 행렬 곱에 선택적 bias를 더해 선형층을 실행한다."""
            result = keep(self.tt.matmul(value, self.backend._weight(module.weight),
                                         transpose_b=True, compute_kernel_config=self.backend.config))
            self.backend.counts["native_vision_matmul"] += 1
            if module.bias is not None:
                bias = self.constant((name, "bias"), module.bias.reshape(1, 1, 1, -1))
                result = keep(self.tt.add(result, bias))
            return result

        def norm(value, module, name):
            """동결된 계수를 사용해 NPU에서 LayerNorm을 계산한다."""
            gamma = self.constant((name, "gamma"), module.weight.reshape(1, 1, 1, -1))
            beta = self.constant((name, "beta"), module.bias.reshape(1, 1, 1, -1))
            return keep(self.tt.layer_norm(value, weight=gamma, bias=beta, epsilon=module.eps,
                                           compute_kernel_config=self.backend.config))

        try:
            # 1. CPU에서 영상을 패치 행렬로 펼친 후 NPU로 한 번 올린다.
            patch = self.vision.embeddings.patch_embedding
            patch_size = patch.kernel_size[0]
            local_batch = image.shape[0] // self.backend.num_devices
            grid = expected // patch_size
            sequence = grid * grid
            patches = F.unfold(image.float(), kernel_size=patch.kernel_size, stride=patch.stride,
                               padding=patch.padding, dilation=patch.dilation).transpose(1, 2)
            patches = keep(self.backend._upload(patches.reshape(-1, patches.shape[-1])))
            patch_weight = self.constant("patch_weight", patch.weight.flatten(1))
            hidden = keep(self.tt.matmul(patches, patch_weight, transpose_b=True,
                                         compute_kernel_config=self.backend.config))
            self.backend.counts["native_vision_matmul"] += 1
            hidden = keep(self.tt.reshape(hidden, (local_batch, 1, sequence, patch.weight.shape[0])))
            if patch.bias is not None:
                hidden = keep(self.tt.add(hidden, self.constant("patch_bias", patch.bias.reshape(1, 1, 1, -1))))
            position = self.constant("position", self.vision.embeddings.position_embedding.weight.reshape(1, 1, sequence, -1))
            hidden = keep(self.tt.add(hidden, position))
            for index, layer in enumerate(self.vision.encoder.layers):
                # 2. 각 인코더 층: 정규화 → 자기 어텐션 → 잔차 덧셈.
                prefix = f"layer_{index}"
                residual = hidden
                normalized = norm(hidden, layer.layer_norm1, prefix + "_norm1")
                attention = layer.self_attn
                # Q/K/V를 한 행렬로 묶어 행렬 곱 한 번으로 계산한 뒤 헤드별로 나눈다.
                qkv_weight = self.constant((prefix, "qkv_weight"), torch.cat(
                    [attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight], dim=0))
                qkv_bias = self.constant((prefix, "qkv_bias"), torch.cat(
                    [attention.q_proj.bias, attention.k_proj.bias, attention.v_proj.bias], dim=0).reshape(1, 1, 1, -1))
                qkv = keep(self.tt.matmul(normalized, qkv_weight, transpose_b=True,
                                          compute_kernel_config=self.backend.config))
                self.backend.counts["native_vision_matmul"] += 1
                qkv = keep(self.tt.add(qkv, qkv_bias))
                qkv = keep(self.tt.typecast(qkv, self.tt.bfloat16))
                heads = self.tt.experimental.nlp_create_qkv_heads(
                    qkv, num_heads=attention.num_heads, num_kv_heads=attention.num_heads,
                    transpose_k_heads=False)
                query, key, value = [keep(tensor) for tensor in heads]
                attended = keep(self.tt.transformer.scaled_dot_product_attention(
                    query, key, value, is_causal=False, scale=attention.scale,
                    compute_kernel_config=self.backend.config))
                attended = keep(self.tt.experimental.nlp_concat_heads(attended))
                attended = keep(self.tt.typecast(attended, self.tt.float32))
                projected = linear(attended, attention.out_proj, prefix + "_out")
                hidden = keep(self.tt.add(residual, projected))
                residual = hidden
                # 3. 다시 정규화 → 두 선형층과 GELU → 잔차 덧셈으로 층을 마무리한다.
                normalized = norm(hidden, layer.layer_norm2, prefix + "_norm2")
                feedforward = linear(normalized, layer.mlp.fc1, prefix + "_fc1")
                activation = self.vision.config.hidden_act
                if activation not in {"gelu_pytorch_tanh", "gelu", "gelu_new"}:
                    raise ValueError(f"Unsupported vision activation {activation}")
                variant = self.tt.GeluVariant.Accurate if activation == "gelu" else self.tt.GeluVariant.Tanh
                feedforward = keep(self.tt.gelu(feedforward, variant=variant))
                feedforward = linear(feedforward, layer.mlp.fc2, prefix + "_fc2")
                hidden = keep(self.tt.add(residual, feedforward))
            hidden = norm(hidden, self.vision.post_layernorm, "post_norm")
            # 4. 영상 패치 수를 줄이고 언어 모델이 받을 특징 차원으로 연결한다.
            # 연결층은 이웃 영상 패치를 채널 쪽으로 묶는 pixel shuffle을 사용한다.
            # 원본의 두 공간축 교환 순서를 유지하고, 타일에 맞지 않는 차원은 row-major로 다룬다.
            scale = self.connector.scale_factor
            hidden = keep(self.tt.to_layout(hidden, self.tt.ROW_MAJOR_LAYOUT))
            hidden = keep(self.tt.reshape(hidden, (local_batch, grid, grid // scale, self.vision.config.hidden_size * scale)))
            hidden = keep(self.tt.permute(hidden, (0, 2, 1, 3)))
            hidden = keep(self.tt.reshape(hidden, (local_batch, grid // scale, grid // scale,
                                                   self.vision.config.hidden_size * scale * scale)))
            hidden = keep(self.tt.permute(hidden, (0, 2, 1, 3)))
            hidden = keep(self.tt.reshape(hidden, (local_batch, 1, sequence // (scale * scale),
                                                   self.vision.config.hidden_size * scale * scale)))
            hidden = keep(self.tt.to_layout(hidden, self.tt.TILE_LAYOUT))
            hidden = linear(hidden, self.connector.modality_projection.proj, "connector")
            output = self.backend._download(hidden)
            self.backend.counts["native_frozen_vision"] += 1
            return output.reshape(image.shape[0], sequence // (scale * scale), -1)
        finally:
            # 결과를 CPU로 받은 뒤 이번 호출의 중간 텐서를 생성 역순으로 해제한다.
            # view가 공유하는 메모리를 고려하며, 재사용할 가중치 캐시는 유지한다.
            for tensor in reversed(temporaries):
                self.tt.deallocate(tensor)
            self.backend.seconds["native_frozen_vision"] += time.perf_counter() - start


def install_native_vision(policy, backend):
    """이미지 임베딩 호출을 실험용 경로로 연결하고 장치 정리 콜백을 등록한다."""
    expert = policy.model.vlm_with_expert
    implementation = NativeFrozenVision(expert, backend)

    def embed_image(_expert, image):
        """원본 메서드와 같은 호출 형태로 실험용 영상 인코더를 실행한다."""
        return implementation(image)

    expert.embed_image = MethodType(embed_image, expert)
    backend.cleanup_callbacks.append(implementation.close)
    return implementation
