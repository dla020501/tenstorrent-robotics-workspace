"""PyTorch 모델의 행렬 연산을 TT-NN으로 실행하고 역전파까지 연결한다.

순전파는 입력에서 출력을 계산하는 과정, 역전파는 손실에서 가중치 기울기를 구하는 과정이다.
가중치·중간 결과·기울기는 CPU와 NPU 사이를 오간다.
행렬 연산은 NPU가, optimizer와 정규화·임베딩·일부 원소별 연산은 CPU가 맡는다.
모델 전체가 NPU에 상주하는 구조는 아니며, TT-NN 연산 실패 시 CPU로 자동 대체하지 않는다.
"""
import math
import os
import time
from collections import Counter
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class TTBackend:
    """NPU 장치 묶음과 가중치 캐시, 데이터 전송 및 연산 기록을 관리한다."""
    def __init__(self, device_id=0, precision="fp32", device_ids=None):
        """접근할 칩을 제한하고 NPU mesh와 행렬 연산 정밀도를 설정한다."""
        self.device_ids = list(device_ids) if device_ids is not None else [device_id]
        self.num_devices = len(self.device_ids)
        if self.num_devices < 1 or len(set(self.device_ids)) != self.num_devices:
            raise ValueError("Choose distinct physical NPU device IDs")
        # mesh 크기만 지정하면 드라이버가 Galaxy의 다른 칩까지 열 수 있다.
        # TT-NN을 가져오기 전에 장치 접근 범위를 제한하되, 호출자가 준 마스크는 유지한다.
        os.environ.setdefault("TT_VISIBLE_DEVICES", ",".join(map(str, self.device_ids)))
        import ttnn

        self.tt = ttnn
        self.device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, self.num_devices),
                                          physical_device_ids=self.device_ids)
        self.dtype = ttnn.float32 if precision == "fp32" else ttnn.bfloat16
        self.config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True,
        )
        self.cache = {}
        self.counts = Counter()
        self.seconds = Counter()
        self.enabled = True
        self.cleanup_callbacks = []

    @contextmanager
    def cpu_reference(self):
        """검증 구간에서만 CPU 기준 계산을 사용하고, 끝나면 이전 설정을 복구한다."""
        previous = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = previous

    def _upload(self, tensor, replicate=False):
        """배치 데이터는 칩별로 나누고 공유 가중치는 각 칩에 복사해 업로드한다."""
        mapper = None
        if self.num_devices > 1:
            # 예: 첫 차원 길이가 32이고 NPU가 4개이면 각 칩이 8개씩 맡는다.
            # replicate=True인 가중치는 나누지 않고 모든 칩에 같은 값을 둔다.
            if not replicate and tensor.shape[0] % self.num_devices:
                raise ValueError("The leading data dimension must divide across the NPU mesh")
            mapper = self.tt.ReplicateTensorToMesh(self.device) if replicate else self.tt.ShardTensorToMesh(self.device, dim=0)
        return self.tt.from_torch(tensor.detach().float().contiguous(),
                                 dtype=self.dtype, layout=self.tt.TILE_LAYOUT,
                                 device=self.device, mesh_mapper=mapper)

    def _download(self, tensor):
        """칩별 결과를 첫 번째 차원으로 합쳐 독립적인 CPU FP32 텐서로 받는다."""
        composer = self.tt.ConcatMeshToTensor(self.device, dim=0) if self.num_devices > 1 else None
        return self.tt.to_torch(tensor, mesh_composer=composer).float().clone()

    def _weight(self, parameter):
        """같은 버전의 가중치는 NPU 캐시를 재사용하고, optimizer 갱신 후에는 다시 올린다."""
        key = id(parameter)
        cached = self.cache.get(key)
        # PyTorch는 파라미터를 제자리에서 갱신하면 _version을 올린다.
        if cached is None or cached[0] != parameter._version:
            if cached is not None:
                self.tt.deallocate(cached[1])
            cached = (parameter._version, self._upload(parameter, replicate=True))
            self.cache[key] = cached
        return cached[1]

    def mm(self, left, right, *, transpose_left=False, transpose_right=False,
           weight=None, phase="forward"):
        """행렬 곱을 NPU에서 계산하고 결과 회수·임시 메모리 해제·시간 집계를 처리한다."""
        if not self.enabled:
            # cpu_reference()로 명시적으로 선택한 비교용 경로이다.
            return torch.matmul(left.transpose(-1, -2) if transpose_left else left,
                                right.transpose(-1, -2) if transpose_right else right)
        start = time.perf_counter()
        ta = self._upload(left)
        persistent = isinstance(weight, nn.Parameter)
        tb = self._weight(weight) if persistent else self._upload(right, replicate=weight is not None)
        tc = None
        try:
            tc = self.tt.matmul(ta, tb, transpose_a=transpose_left,
                               transpose_b=transpose_right,
                               compute_kernel_config=self.config)
            result = self._download(tc)
            if self.num_devices > 1 and phase == "backward_weight":
                # 각 칩은 자기 배치 구간의 가중치 기울기를 계산한다.
                # 전체 손실에서 이미 평균을 냈으므로 칩별 기여는 다시 평균 내지 않고 합한다.
                result = result.reshape(self.num_devices, left.shape[-1], right.shape[-1]).sum(0)
            self.counts[phase] += 1
            return result
        finally:
            self.tt.deallocate(ta)
            if not persistent:
                self.tt.deallocate(tb)
            if tc is not None:
                self.tt.deallocate(tc)
            self.seconds[phase] += time.perf_counter() - start

    def close(self):
        """추가 실행 경로와 가중치 캐시를 정리한 뒤 NPU mesh를 닫는다."""
        for callback in self.cleanup_callbacks:
            callback()
        self.cleanup_callbacks.clear()
        for _, tensor in self.cache.values():
            self.tt.deallocate(tensor)
        self.cache.clear()
        self.config = None
        device, self.device = self.device, None
        self.tt.close_mesh_device(device)

    def frozen_vision_attention(self, query, key, value, scale):
        """학습하지 않는 영상 인코더의 마스크 없는 어텐션을 NPU 융합 연산으로 계산한다.

        SDPA 입력은 BF16이고 누적 계산에는 FP32 레지스터를 사용한다.
        나머지 행렬 연산 입력 정밀도와 구분되는 경로이다.
        """
        if not self.enabled:
            return F.scaled_dot_product_attention(query, key, value, scale=scale)
        start = time.perf_counter()
        mapper = self.tt.ShardTensorToMesh(self.device, dim=0) if self.num_devices > 1 else None
        tensors = [self.tt.from_torch(t.detach().contiguous(), dtype=self.tt.bfloat16,
                                     layout=self.tt.TILE_LAYOUT, device=self.device, mesh_mapper=mapper)
                   for t in [query, key, value]]
        output = None
        try:
            output = self.tt.transformer.scaled_dot_product_attention(
                *tensors, is_causal=False, scale=scale, compute_kernel_config=self.config)
            result = self._download(output)
            self.counts["frozen_vision_sdpa"] += 1
            return result
        finally:
            for tensor in tensors:
                self.tt.deallocate(tensor)
            if output is not None:
                self.tt.deallocate(output)
            self.seconds["frozen_vision_sdpa"] += time.perf_counter() - start

    def statistics(self):
        """실제 연산 횟수·시간·정밀도·장치 목록을 결과 기록용으로 반환한다."""
        return {"operation_calls": dict(self.counts), "operation_wall_seconds": dict(self.seconds),
                "matmul_calls": {k: v for k, v in self.counts.items() if k != "frozen_vision_sdpa"},
                "matrix_precision": str(self.dtype), "frozen_vision_attention_precision": "bf16",
                "device_ids": self.device_ids, "num_devices": self.num_devices,
                "tt_visible_devices": os.environ.get("TT_VISIBLE_DEVICES"),
                "weight_gradient_reduction": "sum of per-chip batch contributions on host",
                "execution": "hybrid_ttnn_no_matmul_fallback"}


class _Linear(torch.autograd.Function):
    """NPU 선형층을 PyTorch 자동 미분에 연결하는 다리."""
    @staticmethod
    def forward(ctx, x, weight, bias, backend):
        """입력 x와 가중치 W로 y = x @ W.T + bias를 계산한다."""
        ctx.backend = backend
        ctx.save_for_backward(x, weight)
        # 배치·토큰 차원을 하나로 펼쳐 [처리할 행 수, 입력 특징 수] 행렬로 계산한다.
        output = backend.mm(x.reshape(-1, x.shape[-1]), weight,
                            transpose_right=True, weight=weight)
        output = output.reshape(*x.shape[:-1], weight.shape[0])
        return output + bias if bias is not None else output

    @staticmethod
    def backward(ctx, grad_output):
        """출력 기울기로 입력·가중치 기울기를 NPU에서, bias 기울기를 CPU에서 계산한다."""
        x, weight = ctx.saved_tensors
        flat_grad = grad_output.reshape(-1, grad_output.shape[-1])
        dx = dw = db = None
        # y = x @ W.T의 미분: dx = dy @ W, dW = dy.T @ x.
        # needs_input_grad가 거짓이면 필요 없는 기울기 계산은 건너뛴다.
        if ctx.needs_input_grad[0]:
            dx = ctx.backend.mm(flat_grad, weight, weight=weight, phase="backward_input").reshape_as(x)
        if ctx.needs_input_grad[1]:
            dw = ctx.backend.mm(flat_grad, x.reshape(-1, x.shape[-1]),
                                transpose_left=True, phase="backward_weight")
        if ctx.needs_input_grad[2]:
            db = flat_grad.sum(0)
        return dx, dw, db, None


class TTLinear(nn.Module):
    """원본 nn.Linear의 파라미터와 이름을 유지하는 NPU 선형층."""
    def __init__(self, original, backend):
        """원본 가중치를 공유해 optimizer와 체크포인트의 연결을 유지한다."""
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.backend = backend

    def forward(self, x):
        """선형층 계산을 호출하고 원본 모델의 제자리 덧셈에 대비해 출력을 복사한다."""
        if not self.backend.enabled:
            return F.linear(x, self.weight, self.bias)
        # 원본 디코더는 잔차를 +=로 더한다. 사용자 정의 autograd 출력의 view를
        # 제자리에서 바꾸면 문제가 생길 수 있어 별도 텐서로 복사한다.
        return _Linear.apply(x, self.weight, self.bias, self.backend).clone()


class TTPatchConv(nn.Module):
    """CPU에서 영상을 패치로 펼치고 NPU 행렬 곱으로 패치 임베딩을 계산한다."""
    def __init__(self, original, backend):
        """원본 합성곱의 가중치·커널·이동 간격을 보존하고 지원 여부를 확인한다."""
        super().__init__()
        if original.groups != 1:
            raise ValueError("Only ungrouped patch convolution is supported")
        self.weight, self.bias = original.weight, original.bias
        self.kernel_size, self.stride = original.kernel_size, original.stride
        self.padding = (0, 0) if original.padding == "valid" else original.padding
        if isinstance(self.padding, str):
            raise ValueError(f"Unsupported convolution padding {self.padding}")  # noqa: TRY004 - 자료형 오류가 아니라 지원하지 않는 padding 값이다.
        self.dilation = original.dilation
        self.backend = backend

    def forward(self, x):
        """[배치, 채널, 높이, 너비] 영상을 패치 행렬로 바꾼 뒤 원래 출력 격자로 복원한다."""
        # unfold로 각 패치의 픽셀을 한 줄에 놓으면 합성곱을 행렬 곱으로 표현할 수 있다.
        patches = F.unfold(x, self.kernel_size, dilation=self.dilation,
                           padding=self.padding, stride=self.stride).transpose(1, 2)
        output = _Linear.apply(patches, self.weight.flatten(1), self.bias, self.backend)
        height, width = [math.floor((size + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1)
                         for size, pad, dilation, kernel, stride in zip(
                             x.shape[-2:], self.padding, self.dilation, self.kernel_size, self.stride)]
        return output.transpose(1, 2).reshape(x.shape[0], self.weight.shape[0], height, width)


class _Matmul(torch.autograd.Function):
    """어텐션의 일반 행렬 곱과 그 기울기를 NPU 연산에 연결한다."""
    @staticmethod
    def forward(ctx, left, right, backend):
        """두 행렬을 곱하고 역전파에 필요한 입력을 저장한다."""
        ctx.save_for_backward(left, right)
        ctx.backend = backend
        return backend.mm(left, right, phase="attention_forward")

    @staticmethod
    def backward(ctx, grad_output):
        """곱셈 규칙으로 양쪽 기울기를 구하고 브로드캐스팅된 차원을 원래 크기로 합산한다."""
        left, right = ctx.saved_tensors
        dl = dr = None
        # C = A @ B이면 dA = dC @ B.T, dB = A.T @ dC이다.
        if ctx.needs_input_grad[0]:
            dl = ctx.backend.mm(grad_output, right, transpose_right=True,
                                phase="attention_backward").sum_to_size(left.shape)
        if ctx.needs_input_grad[1]:
            dr = ctx.backend.mm(left, grad_output, transpose_left=True,
                                phase="attention_backward").sum_to_size(right.shape)
        return dl, dr, None


def install_ttnn(policy, backend):
    """파라미터 이름을 유지하며 선형층·패치 합성곱·어텐션을 TT-NN 실행에 연결한다."""
    replaced = []

    def visit(module, prefix=""):
        """하위 모듈을 재귀적으로 찾아 지원하는 층을 NPU 래퍼로 교체한다."""
        for name, child in list(module.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                setattr(module, name, TTLinear(child, backend))
                replaced.append(path)
            elif isinstance(child, nn.Conv2d):
                setattr(module, name, TTPatchConv(child, backend))
                replaced.append(path)
            else:
                visit(child, path)

    visit(policy)
    expert = policy.model.vlm_with_expert

    def attention(mask, batch_size, head_dim, query, key, value):
        """행동·언어 어텐션의 두 행렬 곱은 NPU에서, 마스크·softmax는 CPU에서 계산한다."""
        # Q 헤드 수가 K/V보다 많은 구조이므로 K/V를 복제해 헤드 수를 맞춘다.
        groups = expert.num_attention_heads // expert.num_key_value_heads
        key = key.repeat_interleave(groups, dim=2).transpose(1, 2)
        value = value.repeat_interleave(groups, dim=2).transpose(1, 2)
        query = query.transpose(1, 2)
        # 어텐션 계산식: softmax(Q @ K.T / sqrt(head_dim)) @ V.
        # mask=False인 위치는 매우 작은 값으로 채워 해당 토큰을 참조하지 않게 한다.
        logits = _Matmul.apply(query.float(), key.transpose(-1, -2).float(), backend)
        logits = logits * head_dim ** -0.5
        probabilities = logits.masked_fill(~mask[:, None], torch.finfo(logits.dtype).min).softmax(-1)
        result = _Matmul.apply(probabilities, value.float(), backend)
        return result.transpose(1, 2).reshape(batch_size, -1, expert.num_attention_heads * head_dim)

    expert.get_attention_interface = lambda: attention
    # 영상 어텐션도 TT-NN에 연결한다. 동결·평가·마스크 없음 조건에서는
    # 융합 SDPA를 쓰고, 그 외 경로는 NPU 행렬 곱과 CPU softmax를 조합한다.
    from types import MethodType

    def vision_attention(module, hidden_states, attention_mask=None, **kwargs):
        """영상 Q/K/V를 만들고 조건에 따라 융합 SDPA 또는 분리된 어텐션 계산을 선택한다."""
        shape = hidden_states.shape[:-1]
        head_shape = (*shape, -1, module.head_dim)
        q = module.q_proj(hidden_states).view(head_shape).transpose(1, 2)
        k = module.k_proj(hidden_states).view(head_shape).transpose(1, 2)
        v = module.v_proj(hidden_states).view(head_shape).transpose(1, 2)
        if attention_mask is None and not q.requires_grad and not module.training:
            output = backend.frozen_vision_attention(q, k, v, module.scale)
            output = output.transpose(1, 2).reshape(*shape, -1)
            return module.out_proj(output), None
        scores = _Matmul.apply(q, k.transpose(-1, -2), backend) * module.scale
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + attention_mask
        probabilities = scores.softmax(-1)
        probabilities = F.dropout(probabilities, p=module.dropout, training=module.training)
        output = _Matmul.apply(probabilities, v, backend).transpose(1, 2).reshape(*shape, -1)
        return module.out_proj(output), probabilities

    for module in policy.modules():
        if type(module).__name__ == "SmolVLMVisionAttention":
            module.forward = MethodType(vision_attention, module)
    return replaced
