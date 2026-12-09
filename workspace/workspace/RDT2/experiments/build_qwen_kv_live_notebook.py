"""Execute real CPU and PCI6 Qwen inference and publish the paired raw results."""
import ast
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    repo = Path('/workspace/workspace/RDT2')
    permission_path = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_groot_repair_20261117/additional_device_authorization.json')
    permission = json.loads(permission_path.read_text())
    assert permission['user_authorized_PCI'] == 6
    cells = []
    cells.append(nbformat.v4.new_markdown_cell(r'''# Qwen Q/K/V 층별 오차 — 실제 CPU·NPU 실행

**Run All은 CPU 모델과 NPU 모델을 실제로 새로 실행합니다.**
CPU와 NPU가 같은 원시 입력·BF16 체크포인트로 계산한 K/V 텐서를 저장한 뒤 직접 비교합니다.
과거 오차 JSON이나 학습 로그는 결과 계산에 사용하지 않습니다.
Q는 캐시에 남지 않으므로 양쪽 RoPE 함수에서 적용 전·후 값을 관측하고 원래 연산 결과를 그대로 반환합니다.

- NPU: 사용자가 추가 사용을 허용한 **PCI 6번만 사용**합니다. 5번의 기존 학습은 유지합니다.
- 원시 입력: 보존된 실제 증강 배치의 첫 입력 1건입니다. 입력 영상·토큰만 꺼내며, 이전 CPU 특징은 사용하지 않습니다.
- CPU: Torch 2.7.1 / Transformers 4.51.3의 실제 BF16 추론입니다.
- NPU: 현재 RDT2 포트의 `OfficialRecipeQwenConditioner.forward`를 실행합니다. 영상·문장 특징과 K/V를 NPU에서 계산합니다.
- 비교 대상은 앞 14층 K/V입니다. CPU는 앞 14층, NPU는 현재 포트의 전체 28층을 실행하므로 출력된 시간은 공정한 속도 벤치마크가 아닙니다.
- 핵심 연산과 주의할 부분에만 한국어 주석을 달았습니다.

\[
E(\%)=100\frac{\|X_{NPU}-X_{CPU}\|_2}{\|X_{CPU}\|_2}.
\]

각 층의 K/V 중간 특징에 대한 상대 L2 오차이며 로봇 행동값이나 성공률이 아닙니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import Image, display

repo = Path('/workspace/workspace/RDT2')
source = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
permission_path = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_groot_repair_20261117/additional_device_authorization.json')
assert json.loads(permission_path.read_text())['user_authorized_PCI'] == 6
run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
out = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_kv_live') / run_id
out.mkdir(parents=True)
torch.set_num_threads(4)

# 이전 특징 캐시는 사용하지 않고 원래 영상·토큰만 새 실행의 입력으로 꺼냅니다.
batch = torch.load(source / 'inputs/batch_000000001.pt', weights_only=True, mmap=True)
original = batch['raw']
valid = original['attention_mask'][0].bool()
ids = original['input_ids'][:1, valid].clone()
grid = original['image_grid_thw'][:1].clone()
raw = {'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'image_grid_thw': grid,
       'pixel_values': original['pixel_values'][:int(grid.prod())].clone()}
torch.save({'raw': raw}, out / 'input.pt')
del batch, original
print('이번 실행 ID:', run_id)
print('결과 폴더:', out)
print('원시 입력 키:', sorted(raw), '/ 유효 토큰:', ids.shape[1])
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 1. CPU 모델을 새로 실행

입력과 가중치의 실제 바이트 해시를 기록합니다. `.to(BF16)`는 원래 학습처럼 RoPE 버퍼의 자료형까지 맞추기 위한 설정입니다.
아래 코드는 별도의 고정 CPU 환경에서 실제로 실행됩니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''cpu_code = r"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, time
import torch
import transformers
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen_impl

torch.set_num_threads(16)
out = Path(__OUTPUT_DIR__)
raw = torch.load(out / 'input.pt', weights_only=True)['raw']
started = time.monotonic()
input_hash = hashlib.sha256()
for name, value in sorted(raw.items()):
    input_hash.update((name + str(value.shape) + str(value.dtype)).encode())
    input_hash.update(memoryview(value.contiguous().view(torch.uint8).numpy()).cast('B'))
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    '/data/s2/minseok/rdt2-assets/rdt2_vq', local_files_only=True,
    torch_dtype=torch.bfloat16, attn_implementation='sdpa')

# 체크포인트의 BF16 가중치와 원래 학습의 BF16 RoPE 버퍼를 사용합니다.
model = model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
weight_hash = hashlib.sha256()
state = model.state_dict()
for name, value in sorted(state.items()):
    tensor = value.bfloat16().contiguous()
    weight_hash.update((name + str(tensor.shape)).encode())
    weight_hash.update(memoryview(tensor.view(torch.uint8).numpy()).cast('B'))
weight_count = len(state)
model.model.layers = torch.nn.ModuleList(model.model.layers[:14])
model.lm_head = torch.nn.Identity()

# Q는 KV 캐시에 없으므로 실제 RoPE 함수의 입력과 출력을 관측합니다.
class CaptureRotary:
    def __init__(self, original):
        self.original = original
        self.before, self.after = [], []

    def __call__(self, query, key, *args, **kwargs):
        self.before.append(query.detach().clone())
        q, k = self.original(query, key, *args, **kwargs)
        self.after.append(q.detach().clone())
        return q, k

rotary_capture = CaptureRotary(qwen_impl.apply_multimodal_rotary_pos_emb)
qwen_impl.apply_multimodal_rotary_pos_emb = rotary_capture
infer_started = time.monotonic()
with torch.inference_mode():
    result = model(**raw, use_cache=True)
infer_seconds = time.monotonic() - infer_started
qwen_impl.apply_multimodal_rotary_pos_emb = rotary_capture.original
assert len(rotary_capture.before) == len(rotary_capture.after) == 14
cache = [tuple(t.detach().clone() for t in result.past_key_values[i]) for i in range(14)]
metadata = {'backend': 'CPU', 'run_id': out.name, 'input_sha256': input_hash.hexdigest(),
    'weight_sha256': weight_hash.hexdigest(), 'weight_count': weight_count,
    'valid_tokens': int(raw['input_ids'].shape[1]), 'torch': str(torch.__version__),
    'transformers': str(transformers.__version__), 'inference_seconds': infer_seconds,
    'total_seconds': time.monotonic()-started, 'completed_utc': datetime.now(timezone.utc).isoformat(),
    'CPU_precomputed_features_used': False, 'NPU_access_denied': True}
torch.save({'cache': cache, 'metadata': metadata, 'q_before_rope': rotary_capture.before,
    'q_after_rope': rotary_capture.after}, out / 'CPU_raw.pt')
(out / 'CPU_execution.json').write_text(json.dumps(metadata, indent=2))
print('EXECUTION_RESULT ' + json.dumps(metadata))
"""
cpu_code = cpu_code.replace('__OUTPUT_DIR__', repr(str(out)))
cpu_python = source / 'cpu_env/bin/python'
cpu_process = subprocess.run([str(cpu_python), '-c', cpu_code], cwd=repo,
    capture_output=True, text=True, check=True, timeout=600)
cpu_metadata = json.loads(next(line.removeprefix('EXECUTION_RESULT ') for line in
    cpu_process.stdout.splitlines() if line.startswith('EXECUTION_RESULT ')))
print(json.dumps(cpu_metadata, ensure_ascii=False, indent=2))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 2. NPU 6번에서 현재 RDT2 Qwen 포트를 새로 실행

장치를 열기 전에 6번에 다른 프로세스가 없는지 확인합니다. 5번은 열거나 중단하지 않습니다.
가중치 로드와 위치·패딩 메타데이터 준비를 제외한 시각·언어 신경망 계산은 NPU에서 수행합니다.
아래 `conditioner.forward(...)`가 실제 NPU 순전파입니다.
결과에 표시되는 `torch`의 `+cpu`는 호스트용 PyTorch 빌드 이름입니다. 신경망 순전파의 실제 실행 장치는 TTML/TTNN이 연 PCI 6번입니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''npu_code = r"""
import os

# 필터는 TTNN/TTML을 불러오기 전에 설정합니다. 물리 6번이 논리 0번이 됩니다.
os.environ['TT_VISIBLE_DEVICES'] = '6'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, subprocess, time
# Torch는 체크포인트·원시 입력 파일을 읽고, NPU 출력을 저장하는 호스트 역할입니다.
# 아래 신경망은 torch.nn 모델이나 torch_xla가 아니라 TTML/TTNN 구현으로 실행합니다.
import torch
# TTNN은 Tenstorrent 장치 텐서·커널 실행 API, TTML은 그 위의 자동 미분 계층입니다.
import ttnn
import ttml
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from ttml.common.utils import no_grad
# 이 구현 안에서 vision → 영상/텍스트 결합 → Qwen 28층을 NPU 연산으로 호출합니다.
from tenstorrent.official_recipe_conditioner import OfficialRecipeQwenConditioner
from tenstorrent.ttml_qwen_language import TextRoPE

torch.set_num_threads(4)
out = Path(__OUTPUT_DIR__)
# 이 시점의 raw는 CPU 메모리에 있는 영상·토큰입니다. 계산 결과나 CPU 특징이 아닙니다.
raw = torch.load(out / 'input.pt', weights_only=True)['raw']
started = time.monotonic()
input_hash = hashlib.sha256()
for name, value in sorted(raw.items()):
    input_hash.update((name + str(value.shape) + str(value.dtype)).encode())
    input_hash.update(memoryview(value.contiguous().view(torch.uint8).numpy()).cast('B'))
checkpoint = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
config = Qwen2_5_VLConfig.from_pretrained(checkpoint, local_files_only=True)
# 현재 포트가 요구하는 영상 토큰 구분 메타데이터를 같은 원시 토큰에서 만듭니다.
raw['mm_token_type_ids'] = (raw['input_ids'] == config.image_token_id).long()
index = json.loads((checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
weights = {}
# safetensors에서 읽을 때는 CPU 텐서입니다. 아래 conditioner 생성 시 장치 텐서로 올립니다.
for filename in sorted(set(index.values())):
    with safe_open(checkpoint / filename, framework='pt', device='cpu') as shard:
        for name in shard.keys():
            weights[name] = shard.get_tensor(name)
weight_hash = hashlib.sha256()
for name, value in sorted(weights.items()):
    tensor = value.bfloat16().contiguous()
    weight_hash.update((name + str(tensor.shape)).encode())
    weight_hash.update(memoryview(tensor.view(torch.uint8).numpy()).cast('B'))
weight_count = len(weights)

# 진행 중인 5번 학습은 유지하고 6번의 소유 상황만 확인합니다.
audit_code = "import os,json;from pathlib import Path;print(json.dumps([{'pid':int(p.name),'device':os.path.realpath(f)} for p in Path('/proc').iterdir() if p.name.isdigit() and (p/'fd').exists() for f in (p/'fd').iterdir() if os.path.realpath(f).startswith('/dev/tenstorrent/')]))"
owners = json.loads(subprocess.run(['sudo', '-n', 'python3', '-c', audit_code], check=True,
    capture_output=True, text=True).stdout)
for pid in {row['pid'] for row in owners if row['device'] == '/dev/tenstorrent/6'}:
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(bytes([0]), b' ').decode().strip()
    assert command == '/opt/venvs/tools/bin/python /opt/venvs/tools/bin/tt-smi', (pid, command)
(out / 'before_open_owners.json').write_text(json.dumps(owners, indent=2))
# TTML이 사용할 실제 Tenstorrent 장치를 엽니다. 1×1 mesh = NPU 한 칩입니다.
context = ttml.autograd.AutoContext.get_instance()
context.open_device([1, 1], [0])
opened = sorted({int(Path(os.path.realpath(fd)).name) for fd in Path('/proc/self/fd').iterdir()
    if os.path.realpath(fd).startswith('/dev/tenstorrent/')})
assert opened == [6], opened
# 드라이버 FD까지 검사해 다른 칩을 열지 않았는지 확인합니다. XLA 장치 생성이 아닙니다.
device = context.get_device()
grid = device.compute_with_storage_grid_size()
(out / 'NPU_stage.json').write_text(json.dumps({'stage': 'loading NPU weights', 'opened_PCI': opened}))
# 생성자 내부의 TTML Tensor.from_numpy가 가중치를 TTNN 장치 텐서로 변환·업로드합니다.
conditioner = OfficialRecipeQwenConditioner(config, weights)
del weights
for parameter in conditioner.parameters.values():
    # 이번 실험은 고정 가중치의 추론 비교이므로 Qwen 파라미터를 갱신하지 않습니다.
    parameter.set_requires_grad(False)

# Q(28 heads)만 수집하고 K(4 heads)는 원래 경로로 그대로 계산합니다.
class CaptureTextRotary:
    def __init__(self, original):
        self.original = original
        self.before, self.after = [], []

    def __call__(self, ctx, x, cos, sin):
        # get_value는 NPU 텐서를 꺼냅니다. 아직 CPU 복사가 발생하지 않습니다.
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        capture = value.shape[1] == 28 and len(self.before) < 14
        if capture:
            # to_torch는 관측용 장치→호스트 복사입니다. Q 계산을 Torch로 대신하지 않습니다.
            self.before.append(ttnn.to_torch(value).clone())
        # 원래 TTNN multiply/add로 RoPE를 계산하고 그 장치 텐서를 그대로 반환합니다.
        result = self.original(ctx, x, cos, sin)
        if capture:
            self.after.append(ttnn.to_torch(result).clone())
        return result

rotary_capture = CaptureTextRotary(TextRoPE.forward)
TextRoPE.forward = staticmethod(rotary_capture)

# 원시 영상과 토큰에서 시각·언어 특징을 NPU 위에서 새로 계산합니다.
(out / 'NPU_stage.json').write_text(json.dumps({'stage': 'running real NPU forward', 'opened_PCI': opened}))
infer_started = time.monotonic()
# 이 no_grad는 ttml.common.utils의 기능입니다. TTML의 미분 그래프 기록만 끕니다.
with no_grad():
    # 내부 호출: Q/K/V projection → 헤드 분리 → Q/K RoPE → attention → MLP.
    # projection은 DirectLinear → sfpu_linear.linear → TTNN generic_op → C++ 커널로 내려갑니다.
    hidden, native_cache, features, length = conditioner.forward(raw, return_cache=True)
# 비동기 NPU 계산이 끝날 때까지 기다린 후 측정하고 출력을 읽습니다.
ttnn.synchronize_device(device)
infer_seconds = time.monotonic() - infer_started
TextRoPE.forward = staticmethod(rotary_capture.original)
assert len(rotary_capture.before) == len(rotary_capture.after) == 14

# 실제 계산한 원시 NPU 텐서를 보존해 아래의 오차 계산에 사용합니다.
# 여기서 to_torch로 읽은 값이 이후 CPU/NPU L1·L2 계산의 NPU 쪽 원시 데이터입니다.
cache = [tuple(ttnn.to_torch(t.get_value(ttml.autograd.PreferredPrecision.NATIVE)).clone()
    for t in pair) for pair in native_cache[:14]]
extra = {'vision_features': ttnn.to_torch(features.get_value(ttml.autograd.PreferredPrecision.NATIVE)).clone(),
    'language_inputs': ttnn.to_torch(conditioner.language.trace['inputs'].get_value(ttml.autograd.PreferredPrecision.NATIVE)).clone()}
metadata = {'backend': 'NPU', 'run_id': out.name, 'input_sha256': input_hash.hexdigest(),
    'weight_sha256': weight_hash.hexdigest(), 'weight_count': weight_count,
    'opened_PCI': opened, 'compute_grid': [grid.x, grid.y], 'valid_tokens': length,
    'torch': str(torch.__version__), 'inference_seconds': infer_seconds,
    'total_seconds': time.monotonic()-started, 'completed_utc': datetime.now(timezone.utc).isoformat(),
    'CPU_precomputed_features_used': False, 'actual_NPU_forward_executions': 1}
# 저장은 CPU가 담당합니다. 이 torch.save는 신경망 순전파가 아닙니다.
torch.save({'cache': cache, 'metadata': metadata, 'extra': extra,
    'q_before_rope': rotary_capture.before, 'q_after_rope': rotary_capture.after}, out / 'NPU_raw.pt')
context.reset_graph()
ttml.close_device_mesh()
remaining = sorted({os.path.realpath(fd) for fd in Path('/proc/self/fd').iterdir()
    if os.path.realpath(fd).startswith('/dev/tenstorrent/')})
# SDK의 드라이버 FD는 프로세스가 끝날 때까지 유지될 수 있으며 다른 장치는 허용하지 않습니다.
assert set(remaining).issubset({'/dev/tenstorrent/6'}), remaining
metadata['mesh_closed'] = True
metadata['driver_FDs_before_process_exit'] = remaining
(out / 'NPU_execution.json').write_text(json.dumps(metadata, indent=2))
(out / 'NPU_stage.json').write_text(json.dumps({'stage': 'complete', 'opened_PCI': opened}))
print('EXECUTION_RESULT ' + json.dumps(metadata))
"""
npu_code = npu_code.replace('__OUTPUT_DIR__', repr(str(out)))
npu_python = repo / '.venv-train/bin/python'
npu_process = subprocess.run([str(npu_python), '-c', npu_code], cwd=repo,
    capture_output=True, text=True, timeout=900)
(out / 'NPU_stdout.txt').write_text(npu_process.stdout)
(out / 'NPU_stderr.txt').write_text(npu_process.stderr)
assert npu_process.returncode == 0, npu_process.stderr
npu_metadata = json.loads(next(line.removeprefix('EXECUTION_RESULT ') for line in
    npu_process.stdout.splitlines() if line.startswith('EXECUTION_RESULT ')))
assert npu_metadata['opened_PCI'] == [6]
print(json.dumps(npu_metadata, ensure_ascii=False, indent=2))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 3. 새 원시 CPU·NPU 텐서에서 직접 오차 계산

이번 실행 ID·원시 입력 해시·모든 BF16 가중치의 바이트 해시가 일치해야 비교합니다.
CPU의 유효 토큰과 NPU의 앞쪽 유효 토큰을 정렬한 뒤, 각 텐서 전체의 상대 L1·L2, MAE와 최대 절대차를 계산합니다.
상대 L1(%)은 `100 × sum(abs(NPU−CPU)) / sum(abs(CPU))`이며, MAE는 절대차의 평균입니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''cpu_result = torch.load(out / 'CPU_raw.pt', weights_only=True, mmap=True)
npu_result = torch.load(out / 'NPU_raw.pt', weights_only=True, mmap=True)
cpu_meta, npu_meta = cpu_result['metadata'], npu_result['metadata']
for key in ['run_id', 'input_sha256', 'weight_sha256', 'weight_count', 'valid_tokens']:
    assert cpu_meta[key] == npu_meta[key], (key, cpu_meta[key], npu_meta[key])
assert cpu_meta['run_id'] == run_id
assert npu_meta['actual_NPU_forward_executions'] == 1
assert not cpu_meta['CPU_precomputed_features_used'] and not npu_meta['CPU_precomputed_features_used']
length = cpu_meta['valid_tokens']
rows = []
differences = {}
tensor_pairs = {}

# 모든 값은 이번 순전파의 원시 텐서에서 계산합니다. 과거 오차 통계는 읽지 않습니다.
for layer in range(14):
    tensors = [('Q (RoPE 전)', cpu_result['q_before_rope'][layer], npu_result['q_before_rope'][layer]),
        ('Q (RoPE 후)', cpu_result['q_after_rope'][layer], npu_result['q_after_rope'][layer]),
        ('K', cpu_result['cache'][layer][0], npu_result['cache'][layer][0]),
        ('V', cpu_result['cache'][layer][1], npu_result['cache'][layer][1])]
    for kind, cpu_raw, npu_raw in tensors:
        cpu = cpu_raw[:, :, -length:].double()
        npu = npu_raw[:, :, :length].double()
        tensor_pairs[layer, kind] = cpu, npu
        assert cpu.shape == npu.shape and torch.isfinite(cpu).all() and torch.isfinite(npu).all()
        delta = npu - cpu
        norm = cpu.norm()
        assert norm > 0
        relative = float(delta.norm() / norm * 100)
        max_abs = float(delta.abs().max())
        coordinate = list(torch.unravel_index(delta.abs().argmax(), delta.shape))
        coordinate = tuple(int(index) for index in coordinate)
        centered_cpu, centered_npu = cpu.flatten()-cpu.mean(), npu.flatten()-npu.mean()
        pcc = float(torch.dot(centered_cpu, centered_npu) / (centered_cpu.norm()*centered_npu.norm()))
        rows.append({'층': layer+1, '종류': kind, '상대 L2(%)': relative, '최대 절대차': max_abs,
            '상대 L1(%)': float(delta.abs().sum() / cpu.abs().sum() * 100), 'MAE': float(delta.abs().mean()),
            'RMSE': float(delta.square().mean().sqrt()), 'PCC': pcc,
            '최대차 좌표': coordinate, '좌표의 CPU값': float(cpu[coordinate]), '좌표의 NPU값': float(npu[coordinate])})
        differences[f'layer_{layer}_{kind}'] = delta.float()
table = pd.DataFrame(rows)
display(table)
table.to_csv(repo / 'notebooks/qwen_kv_layer_error_ko.csv', index=False)
torch.save(differences, out / 'raw_differences.pt')
summary = {'scope': 'fresh CPU and PCI6 NPU inference; errors directly calculated from raw tensors',
    'run_id': run_id, 'CPU': cpu_metadata, 'NPU': npu_metadata, 'results': rows,
    'max_relative_L2_percent': max(row['상대 L2(%)'] for row in rows),
    'input_and_weights_hashes_match': True, 'historical_error_statistics_used': False}
(out / 'comparison.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print('같은 원시 입력과 가중치 해시: 일치')
print('새 NPU 순전파 실행 횟수:', npu_meta['actual_NPU_forward_executions'])
print('이번에 직접 계산한 최대 상대 L2 오차:', summary['max_relative_L2_percent'], '%')
'''))
    cells.append(nbformat.v4.new_code_cell('''k_error = [row['상대 L2(%)'] for row in rows if row['종류'] == 'K']
v_error = [row['상대 L2(%)'] for row in rows if row['종류'] == 'V']
q_before_error = [row['상대 L2(%)'] for row in rows if row['종류'] == 'Q (RoPE 전)']
q_after_error = [row['상대 L2(%)'] for row in rows if row['종류'] == 'Q (RoPE 후)']
print('Q RoPE 전 오차(%):', q_before_error)
print('Q RoPE 후 오차(%):', q_after_error)
print('V는 매 층 증가했는가?', all(v_error[i] > v_error[i-1] for i in range(1,14)))
print('K는 매 층 증가했는가?', all(k_error[i] > k_error[i-1] for i in range(1,14)))
print('K 감소 구간:', [(i,i+1) for i in range(1,14) if k_error[i] < k_error[i-1]])

fig, ax = plt.subplots(figsize=(9,4.5), layout='constrained')
ax.plot(range(1,15), k_error, 'o-', label='K cache', color='#2864a6')
ax.plot(range(1,15), v_error, 'o-', label='V cache', color='#ba4b36')
ax.plot(range(1,15), q_before_error, 's--', label='Q before RoPE', color='#aa8524')
ax.plot(range(1,15), q_after_error, 's-', label='Q after RoPE', color='#8058a0')
ax.set_xticks(range(1,15))
ax.set(xlabel='Language layer (1-based)', ylabel='Relative L2 error (%)', title='Fresh CPU vs NPU PCI6 inference: raw tensor comparison')
ax.set_ylim(bottom=0)
ax.grid(alpha=0.2)
ax.legend(frameon=False)
fig.savefig('qwen_kv_layer_error_ko.png', dpi=180)
fig.savefig('qwen_kv_layer_error_ko.svg')
plt.close(fig)
display(Image(filename='qwen_kv_layer_error_ko.png'))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 4. 실제 최대 차이 위치와 원소값 확인

이제 원시 NPU 텐서가 있으므로 최대 차이의 head·token·차원 좌표와 CPU/NPU 값을 직접 출력할 수 있습니다.
이 결과는 한 입력의 중간 특징 비교이며, 로봇 rollout 성공 여부는 별도 검증 대상입니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''worst = max(rows, key=lambda row: row['상대 L2(%)'])
print('가장 큰 상대 오차 텐서:', worst['층'], '층', worst['종류'])
cpu_worst, npu_worst = tensor_pairs[worst['층']-1, worst['종류']]
print('실제 원시 텐서 shape:', list(cpu_worst.shape))
print('상대 L2 오차:', worst['상대 L2(%)'], '% / 최대 절대차:', worst['최대 절대차'])
print('최대 절대차 좌표 [batch, KV head, token, channel]:', worst['최대차 좌표'])
print('해당 좌표 CPU값:', worst['좌표의 CPU값'], '/ NPU값:', worst['좌표의 NPU값'])
cpu_sample = cpu_worst[0,0,0,:12].float().tolist()
npu_sample = npu_worst[0,0,0,:12].float().tolist()
display(pd.DataFrame({'첫 토큰/head0의 차원':range(12), 'CPU':cpu_sample, 'NPU':npu_sample,
    'NPU-CPU':[b-a for a,b in zip(cpu_sample,npu_sample)]}))
print('원시 결과 보존:', out / 'CPU_raw.pt', out / 'NPU_raw.pt')
'''))
    for cell in cells:
        if cell.cell_type == 'code':
            tree = ast.parse(cell.source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    if any(isinstance(target, ast.Name) and target.id in ['cpu_code', 'npu_code'] for target in node.targets):
                        ast.parse(node.value.value.replace('__OUTPUT_DIR__', repr('/tmp/compile_only')))
        assert '\x0c' not in cell.source
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
        'language_info': {'name':'python'}, 'scope':'fresh CPU and NPU execution; no historical error statistics'})
    output = repo / 'notebooks/qwen_kv_layer_error_ko.ipynb'
    draft = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_kv_live/draft.ipynb')
    draft.parent.mkdir(exist_ok=True)
    nbformat.write(notebook, draft)
    client = NotebookClient(notebook, timeout=1200, kernel_name='python3', resources={'metadata':{'path':str(output.parent)}})
    client.execute()
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert all(cell.execution_count is not None for cell in code_cells)
    assert not any(item.output_type == 'error' for cell in code_cells for item in cell.outputs)
    nbformat.validate(notebook)
    nbformat.write(notebook, output)
    rendered, _ = HTMLExporter().from_notebook_node(notebook)
    output.with_suffix('.html').write_text(rendered)
    print(json.dumps({'notebook':str(output),'executed_cells':len(code_cells),'actual_NPU_execution':True,'errors':0}))


if __name__ == '__main__':
    main()
