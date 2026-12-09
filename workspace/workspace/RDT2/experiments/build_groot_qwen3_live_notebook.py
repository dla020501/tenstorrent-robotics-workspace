"""Compare fresh GR00T N1.5 vision/Qwen3 features and isolate the decoder error."""
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    repo = Path('/workspace/workspace/RDT2')
    cells = [nbformat.v4.new_markdown_cell('''# GR00T N1.5의 Qwen3-1.7B: 실제 CPU·NPU 비교

Run All은 CPU와 **물리 NPU 6번**을 새로 실행합니다. 저자의 저장된 NPU 출력이나 과거 통계를 비교값으로 사용하지 않습니다.

- 포트: `changh95/GR00T-N1.5-3B-p150@a6a958d29f2a00ac3d608a667bd8f1d31cb49e15`.
- 체크포인트: `nvidia/GR00T-N1.5-3B@869830fc749c35f34771aa5209f923ac57e4564e`의 동일한 BF16 가중치. CPU reference는 이를 FP32로 계산합니다. NPU 계산은 저자의 BF16·HiFi 정책을 따릅니다.
- **N1.5 포트의 Qwen은 Qwen3-1.7B 앞 12개 층입니다.** Qwen2.5-VL이나 Qwen3-32B 포트가 아닙니다.
- 검사 A: 같은 원시 영상·토큰 → 각 장치의 SigLIP 27층·projector·Qwen 12층. 영상 경로를 포함한 차이입니다.
- 검사 B: CPU가 만든 동일한 Qwen 입력 특징 → CPU/NPU Qwen 12층. 영상 경로를 제외해 언어 디코더의 계산 차이를 확인합니다. **검사 B만 CPU 영상 특징을 공통 입력으로 사용합니다.**
- 관측 1건에 대한 중간 특징 비교 후, 같은 데모의 action head 포함 최종 행동값도 별도로 비교합니다. 학습·시뮬레이터 rollout은 실행하지 않습니다.
- [저자 README의 Limitations](https://huggingface.co/changh95/GR00T-N1.5-3B-p150#limitations)도 closed-loop 제어를 미검증으로 명시합니다. 저장된 시뮬 데모 프레임을 사용했다는 것이 rollout 성공을 뜻하지 않습니다.
- NPU 5번 학습은 유지합니다. p150 포트의 명시적 11×10 연산 설정을 Galaxy 12×10 격자의 부분 영역에서 실행하며, 기존 포트 소스는 수정하지 않습니다. trace executor를 쓰지 않는 실제 eager TTNN 순전파입니다.

상대 L2(%) = `100 × norm(NPU − CPU) / norm(CPU)`. 다른 모델·입력·정밀도의 RDT2 K/V 오차와 이 수치를 바로 우열 비교할 수는 없습니다.
''')]
    cells.append(nbformat.v4.new_code_cell('''from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess
import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import Image, display

repo = Path('/workspace/workspace/RDT2')
root = Path('/data/s2/minseok/rdt2-assets/reference/changh95/groot_comparison_20261117')
permission = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_groot_repair_20261117/additional_device_authorization.json')
assert json.loads(permission.read_text())['user_authorized_PCI'] == 6
out = Path('/data/s2/minseok/rdt2-assets/evidence/groot_qwen3_live') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
out.mkdir(parents=True)
torch.set_num_threads(4)
print('새 실행 폴더:', out)

# 학습 환경은 변경하지 않고, 이미 설치된 OpenCV만 전용 경로로 연결합니다.
dependencies = out.parent / 'dependencies'
dependencies.mkdir(exist_ok=True)
installed = Path('/workspace/workspace/.venv/lib/python3.12/site-packages')
for name in ['cv2', 'opencv_python_headless.libs']:
    if not (dependencies / name).exists():
        (dependencies / name).symlink_to(installed / name, target_is_directory=True)

shared_code = r"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, sys, time
import numpy as np
import torch
from PIL import Image
out = Path(__OUTPUT__)
root = Path('/data/s2/minseok/rdt2-assets/reference/changh95/groot_comparison_20261117')
port = root / 'port'
os.environ['HF_HUB_CACHE'] = str(root / 'hf/hub')
os.environ['GR00T_TOKENIZER_DIR_N15'] = str(port / 'code/gr00t_p150/assets/tokenizer/n15')
sys.path.insert(0, str(port / 'code'))
from models.experimental.gr00t.common.preprocessing import Observation, encode
torch.set_num_threads(16)
torch.set_grad_enabled(False)
demo = port / 'code/gr00t_p150/demo/n15'
obsmeta = json.loads((demo / 'observation.json').read_text())
observation = Observation(
    images={name: np.stack([np.asarray(Image.open(demo / filename).convert('RGB')) for filename in files])
        for name, files in obsmeta['cameras'].items()},
    state={name: np.asarray(value, dtype=np.float64) for name, value in obsmeta['state'].items()},
    instruction=obsmeta['instruction'], embodiment_tag=obsmeta['embodiment'])
mi = encode('n15', observation, embodiment='gr1')
encoded_hash = hashlib.sha256()
for name, value in sorted(vars(mi).items()):
    if isinstance(value, torch.Tensor):
        encoded_hash.update((name + str(value.shape) + str(value.dtype)).encode())
        encoded_hash.update(value.contiguous().view(torch.uint8).numpy().tobytes())
encoded_hash = encoded_hash.hexdigest()
input_hash = hashlib.sha256()
input_hash.update(json.dumps(obsmeta, sort_keys=True).encode())
for name, array in sorted(observation.images.items()):
    input_hash.update(name.encode()); input_hash.update(array.tobytes())
input_hash = input_hash.hexdigest()
checkpoint = json.loads((root / 'weights_verified.json').read_text())
shards = {}
for record in checkpoint['verified_shards']:
    sha = hashlib.file_digest((Path(checkpoint['snapshot']) / record['file']).open('rb'), 'sha256').hexdigest()
    assert sha == record['sha256']
    shards[record['file']] = sha
source_hashes = {str(path.relative_to(port)): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
    for path in (port / 'code/models/experimental/gr00t').rglob('*.py')}
""".replace('__OUTPUT__', repr(str(out)))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## CPU: 원시 관측에서 실제 특징 계산

가중치 3개 shard의 실제 SHA256을 검증합니다. CPU에서 vision·projector·12층 Qwen을 실행하고 모든 층 출력과 Qwen 입력을 저장합니다. CPU 프로세스는 NPU 장치 파일 접근을 차단합니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''cpu_code = r"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()
import sys
sys.modules['ttnn'] = None
""" + shared_code + r"""
from models.experimental.gr00t.reference.model import Gr00tReference
reference = Gr00tReference('n15', embodiment='gr1')
start = time.monotonic()
features, taps = reference.backbone(reference.backbone_inputs(mi), return_taps=True)
seconds = time.monotonic() - start
assert all(f'llm_layer_{layer}' in taps for layer in range(12))
torch.save({'taps': taps, 'features': features,
    'input_ids': mi.input_ids, 'slots': mi.slots.slot_of_token,
    'image_slots': [list(run) for run in mi.slots.image_slots]}, out / 'CPU_raw.pt')
embedding = taps['llm_inputs_embeds'].contiguous()
embedding_hash = hashlib.sha256(embedding.numpy().tobytes()).hexdigest()
metadata = {'backend': 'author FP32 CPU reference', 'torch': str(torch.__version__),
    'input_sha256': input_hash, 'encoded_input_sha256': encoded_hash,
    'weight_shard_sha256': shards, 'source_sha256': source_hashes,
    'Qwen_input_sha256': embedding_hash, 'valid_tokens': int(embedding.shape[0]),
    'new_backbone_forward_executions': 1, 'NPU_access_denied': True, 'seconds': seconds,
    'completed_utc': datetime.now(timezone.utc).isoformat()}
(out / 'CPU_execution.json').write_text(json.dumps(metadata, indent=2))
print(json.dumps(metadata, indent=2))
"""
(out / 'CPU_worker.py').write_text(cpu_code)
cpu_python = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116/cpu_env/bin/python')
process = subprocess.run([str(cpu_python), str(out / 'CPU_worker.py')], cwd=repo,
    env={**__import__('os').environ, 'PYTHONPATH': str(repo)}, capture_output=True, text=True, timeout=900)
(out / 'CPU_stdout.txt').write_text(process.stdout); (out / 'CPU_stderr.txt').write_text(process.stderr)
assert process.returncode == 0, process.stderr[-12000:]
cpu_meta = json.loads((out / 'CPU_execution.json').read_text())
print(json.dumps({key: value for key, value in cpu_meta.items() if key != 'source_sha256'}, indent=2))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## NPU: 영상 포함 경로와 동일 입력 Qwen 경로를 각각 실행

아래 `backbone.forward`와 `backbone.stack.forward`가 실제 NPU 연산입니다. 두 번째 경로는 첫 번째 경로의 결과와 별도로 저장합니다. 유효 토큰 위치를 맞춰 padding을 제외하고 비교합니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''npu_code = r"""
import os
os.environ['TT_VISIBLE_DEVICES'] = '6'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
import sys
sys.path.insert(0, '/data/s2/minseok/rdt2-assets/evidence/groot_qwen3_live/dependencies')
""" + shared_code + r"""
import subprocess
import ttnn
from models.experimental.gr00t.common.configs import get_config
from models.experimental.gr00t.common.checkpoint import LazyCheckpoint
from models.experimental.gr00t.tt.policy import TTPolicy
from models.experimental.gr00t.tt.layout import DeviceLayout
from models.experimental.gr00t.tt.weights import TTWeights, rope_transformation_matrix
from models.experimental.gr00t.tt.backbone import BackboneTT
from models.experimental.gr00t.tt.qwen3 import padded_to_rows, rows_to_padded

audit_code = "import os,json;from pathlib import Path;print(json.dumps([{'pid':int(p.name),'device':os.path.realpath(f)} for p in Path('/proc').iterdir() if p.name.isdigit() and (p/'fd').exists() for f in (p/'fd').iterdir() if os.path.realpath(f).startswith('/dev/tenstorrent/')]))"
owners = json.loads(subprocess.run(['sudo', '-n', 'python3', '-c', audit_code],
    check=True, capture_output=True, text=True).stdout)
for pid in {row['pid'] for row in owners if row['device'] == '/dev/tenstorrent/6'}:
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(bytes([0]), b' ').decode().strip()
    assert command == '/opt/venvs/tools/bin/python /opt/venvs/tools/bin/tt-smi', (pid, command)
(out / 'before_open_owners.json').write_text(json.dumps(owners, indent=2))
# 기존 p150 연산 설정을 그대로 유지하고, 더 큰 Galaxy 장치를 직접 엽니다.
device = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=10000000)
device.enable_program_cache()
opened = sorted({int(Path(os.path.realpath(fd)).name) for fd in Path('/proc/self/fd').iterdir()
    if os.path.realpath(fd).startswith('/dev/tenstorrent/')})
assert opened == [6], opened
grid = device.compute_with_storage_grid_size()
assert grid.x >= 11 and grid.y >= 10
cfg = get_config('n15')
layout = DeviceLayout.from_layout(cfg, cfg.layout(cfg.canonical_layout_name))
policy = TTPolicy(dit_backend='ttnn')
(out / 'NPU_stage.json').write_text(json.dumps({'stage': 'loading backbone weights', 'PCI': opened}))
weights = TTWeights.load('n15', cfg.embodiment_id('gr1'), policy, device,
    cache_root=out.parent / 'weight_cache', categories=['vision', 'projector', 'llm'])
trans_mat = ttnn.from_torch(rope_transformation_matrix(), dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
backbone = BackboneTT.build(cfg, layout, policy, weights, LazyCheckpoint('n15'), device,
    trans_mat=trans_mat, collect_taps=True, tap_layers=tuple(range(12)))
device_inputs = backbone.upload_inputs(backbone.all_host_inputs(mi))
(out / 'NPU_stage.json').write_text(json.dumps({'stage': 'vision and Qwen forward'}))
start = time.monotonic()
features = backbone.forward(device_inputs)
full_seconds = time.monotonic() - start
full_taps = {name: padded_to_rows(ttnn.to_torch(value).float(), mi.slots.slot_of_token).squeeze(0)
    for name, value in backbone.taps.items()
    if name.startswith('llm_') or name == 'backbone_features'}
vision_taps = {name: backbone.tower.to_raster(backbone.taps[name])
    for name in ['vit_embeddings', 'vit_block_0', 'vit_block_26', 'vit_post_ln']}
backbone.free_taps()
ttnn.deallocate(features)

# 언어 디코더를 분리한 검사: 같은 FP32 입력을 NPU BF16으로 올려 실제 Qwen 연산을 실행합니다.
cpu = torch.load(out / 'CPU_raw.pt', weights_only=True)
embedding = cpu['taps']['llm_inputs_embeds'].contiguous()
embedding_hash = hashlib.sha256(embedding.numpy().tobytes()).hexdigest()
padded = rows_to_padded(embedding, mi.slots.slot_of_token, layout.s_pad)
device_embedding = ttnn.from_torch(padded, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
    device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
uploaded = padded_to_rows(ttnn.to_torch(device_embedding).float(), mi.slots.slot_of_token).squeeze(0)
start = time.monotonic()
isolated_features = backbone.stack.forward(device_embedding, device_inputs['rope_cos'],
    device_inputs['rope_sin'], trans_mat)
isolated_seconds = time.monotonic() - start
isolated_taps = {name: padded_to_rows(ttnn.to_torch(value).float(), mi.slots.slot_of_token).squeeze(0)
    for name, value in backbone.stack.debug_taps.items()}
torch.save({'full_taps': full_taps, 'vision_taps': vision_taps,
    'isolated_taps': isolated_taps, 'uploaded_Qwen_input': uploaded,
    'input_ids': mi.input_ids}, out / 'NPU_raw.pt')
description = backbone.stack.describe()
ttnn.synchronize_device(device)
weights.release()
ttnn.close_device(device)
assert all(hashlib.file_digest((port / name).open('rb'), 'sha256').hexdigest() == sha
    for name, sha in source_hashes.items())
metadata = {'backend': 'author eager TTNN backbone and Qwen3StackTT', 'torch': str(torch.__version__),
    'opened_PCI': opened, 'compute_grid': [grid.x, grid.y], 'port_operator_grid': [11, 10],
    'input_sha256': input_hash, 'encoded_input_sha256': encoded_hash,
    'weight_shard_sha256': shards, 'source_sha256': source_hashes,
    'isolated_Qwen_input_sha256': embedding_hash, 'new_backbone_forward_executions': 1,
    'additional_isolated_Qwen_forward_executions': 1, 'seconds': full_seconds,
    'isolated_Qwen_seconds': isolated_seconds, 'Qwen': description, 'device_closed': True,
    'completed_utc': datetime.now(timezone.utc).isoformat()}
(out / 'NPU_execution.json').write_text(json.dumps(metadata, indent=2))
(out / 'NPU_stage.json').write_text(json.dumps({'stage': 'complete'}))
print(json.dumps(metadata, indent=2))
"""
(out / 'NPU_worker.py').write_text(npu_code)
process = subprocess.run([str(repo / '.venv-train/bin/python'), str(out / 'NPU_worker.py')],
    cwd=repo, capture_output=True, text=True, timeout=1200)
(out / 'NPU_stdout.txt').write_text(process.stdout); (out / 'NPU_stderr.txt').write_text(process.stderr)
assert process.returncode == 0, process.stderr[-16000:]
npu_meta = json.loads((out / 'NPU_execution.json').read_text())
print(json.dumps({key: value for key, value in npu_meta.items() if key != 'source_sha256'}, indent=2))
'''))
    cells.append(nbformat.v4.new_code_cell('''cpu = torch.load(out / 'CPU_raw.pt', weights_only=True, mmap=True)
npu = torch.load(out / 'NPU_raw.pt', weights_only=True, mmap=True)
for key in ['input_sha256', 'encoded_input_sha256', 'weight_shard_sha256', 'source_sha256']:
    assert cpu_meta[key] == npu_meta[key], key
assert cpu_meta['Qwen_input_sha256'] == npu_meta['isolated_Qwen_input_sha256']
assert torch.equal(cpu['input_ids'], npu['input_ids'])

def metrics(reference, actual):
    reference, actual = reference.double(), actual.double()
    assert reference.shape == actual.shape, (reference.shape, actual.shape)
    assert torch.isfinite(reference).all() and torch.isfinite(actual).all()
    delta = actual - reference
    r, a = reference.flatten(), actual.flatten()
    coordinate = tuple(int(i) for i in torch.unravel_index(delta.abs().argmax(), delta.shape))
    return {'상대 L2(%)': float(delta.norm() / reference.norm() * 100),
        '최대 절대차': float(delta.abs().max()), 'RMSE': float(delta.square().mean().sqrt()),
        'PCC': float(torch.dot(r-r.mean(), a-a.mean()) / ((r-r.mean()).norm() * (a-a.mean()).norm())),
        '최대차 좌표': coordinate, '좌표 CPU값': float(reference[coordinate]), '좌표 NPU값': float(actual[coordinate])}

rows = []
for layer in range(12):
    reference = cpu['taps'][f'llm_layer_{layer}']
    for condition, taps in [('A: vision 포함', npu['full_taps']), ('B: 동일 Qwen 입력', npu['isolated_taps'])]:
        rows.append({'검사': condition, '층': layer+1, **metrics(reference, taps[f'llm_layer_{layer}'])})
table = pd.DataFrame(rows)
display(table)
extra = [
    {'대상': 'A: Qwen 입력(vision 포함)', **metrics(cpu['taps']['llm_inputs_embeds'], npu['full_taps']['llm_inputs_embeds'])},
    {'대상': 'B: 입력 BF16 변환만', **metrics(cpu['taps']['llm_inputs_embeds'], npu['uploaded_Qwen_input'])},
    {'대상': 'A: final norm 이후', **metrics(cpu['features'], npu['full_taps']['backbone_features'])},
    {'대상': 'B: final norm 이후', **metrics(cpu['features'], npu['isolated_taps']['backbone_features'])}]
display(pd.DataFrame(extra))
vision = [{'대상': name, **metrics(cpu['taps'][name], value)} for name, value in npu['vision_taps'].items()]
display(pd.DataFrame(vision))
image_mask = torch.zeros(cpu['taps']['llm_inputs_embeds'].shape[0], dtype=torch.bool)
for low, high in cpu['image_slots']:
    image_mask[low:high] = True
partitions = [{'대상': name, **metrics(cpu['taps']['llm_inputs_embeds'][mask],
    npu['full_taps']['llm_inputs_embeds'][mask])} for name, mask in [('영상 토큰', image_mask), ('텍스트 토큰', ~image_mask)]]
display(pd.DataFrame(partitions))
table.to_csv(repo / 'notebooks/groot_qwen3_cpu_npu_live_ko.csv', index=False)
(out / 'comparison.json').write_text(json.dumps({'scope': 'fresh full backbone and isolated Qwen3 CPU/NPU comparison',
    'CPU': cpu_meta, 'NPU': npu_meta, 'layers': rows, 'additional_comparisons': extra,
    'vision_stages': vision, 'Qwen_input_by_modality': partitions,
    'historical_NPU_outputs_used': False, 'rollouts_executed': 0}, ensure_ascii=False, indent=2))
print('같은 원시 입력·가중치 해시: 일치')
print('전처리 후 영상·토큰·RoPE 등 입력 텐서의 바이트 해시: 일치')
print('결과 폴더:', out)
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 결과를 읽을 때

검사 A와 B를 구분해서 읽어야 합니다. A의 Qwen 입력 차이가 영상 토큰에만 나타난다면, Qwen 이전 vision·projector 경로부터 차이가 있다는 뜻입니다. B는 같은 입력 특징을 사용하므로 언어 디코더 내부의 BF16 변환·연산 차이를 확인하는 검사입니다.

각 층의 잔차 출력과 마지막 RMSNorm 이후 특징은 별도 텐서입니다. 큰 잔차 채널 때문에 전체 상대 L2가 달라질 수 있으므로 마지막 층 수치를 최종 정규화 특징 오차로 대신 읽으면 안 됩니다. PCC가 높아도 값이 같다는 뜻은 아닙니다.

이번 실행은 p150 전용 포트의 연산을 Galaxy 한 칩에서 실행한 결과이며, 저자가 p150에서 보고한 수치나 다른 모든 입력의 동등성을 입증하지 않습니다. 수치 비교로 rollout 성공을 판정할 수 없습니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''figure, axis = plt.subplots(figsize=(9, 4))
for label, condition in [('Vision + Qwen3', 'A: vision 포함'), ('Qwen3, identical input', 'B: 동일 Qwen 입력')]:
    subset = table[table['검사'] == condition]
    axis.plot(subset['층'], subset['상대 L2(%)'], 'o-', label=label)
axis.set(xlabel='Executed Qwen3 layer', ylabel='Relative L2 error (%)',
    title='GR00T N1.5: fresh CPU / PCI6 NPU comparison', xticks=range(1, 13))
axis.legend(); axis.grid(alpha=.3)
figure.tight_layout()
figure.savefig(repo / 'notebooks/groot_qwen3_cpu_npu_live_ko.png', dpi=160)
display(Image(filename=str(repo / 'notebooks/groot_qwen3_cpu_npu_live_ko.png')))
plt.close(figure)
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 저자의 보고값과 같은 데모 행동값으로 비교

저자 README의 데모 1건 비교는 CPU FP32와 NPU **최종 행동값** 사이 PCC 0.99998, 최대 절대차 약 0.030 rad입니다. 50프레임의 중앙 PCC 0.99998·최저 PCC 0.96702는 다른 집계입니다.

아래는 같은 데모·동일 체크포인트·명시적 초기 잡음으로 CPU와 NPU의 전체 정책을 새로 실행합니다. NPU는 저자가 제공한 TTNN action-head 경로를 선택합니다. 저자의 기본 megakernel 경로·p150 측정과 하드웨어·실행 경로가 같지는 않습니다.

전체 모델의 executor가 p150의 정확한 11×10 격자만 허용하므로, **실험 폴더의 포트 복사본에서 격자 검사만 12×10도 허용**합니다. 연산의 11×10 설정과 원본 포트는 유지합니다. 실제 변경 diff를 아래 출력하고 보존합니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''action_cpu_code = r"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()
import sys
sys.modules['ttnn'] = None
""" + shared_code + r"""
from models.experimental.gr00t.reference.model import Gr00tReference
noise_data = json.loads((demo / 'noise.json').read_text())
noise = torch.tensor(noise_data['data'], dtype=torch.float32).reshape(noise_data['shape'])
reference = Gr00tReference('n15', embodiment='gr1')
result = reference.infer(observation, noise=noise)
expected = json.loads((demo / 'expected.json').read_text())
groups = expected['action_groups']
actions = torch.cat([result.actions[name][0] for name in groups], dim=1)
golden = torch.cat([torch.tensor(expected['actions'][name]) for name in groups], dim=1)
torch.save({'actions': actions, 'normalized': result.action_pred_normalized,
    'noise': noise, 'official_FP32_golden': golden}, out / 'CPU_actions.pt')
metadata = {'input_sha256': input_hash, 'encoded_input_sha256': encoded_hash,
    'weight_shard_sha256': shards, 'noise_sha256': hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
    'CPU_vs_official_FP32_max_abs_rad': float((actions-golden).abs().max()),
    'NPU_access_denied': True, 'new_policy_forward_executions': 1, 'timing': result.timing}
(out / 'CPU_actions_execution.json').write_text(json.dumps(metadata, indent=2))
"""
(out / 'CPU_actions_worker.py').write_text(action_cpu_code)
process = subprocess.run([str(cpu_python), str(out / 'CPU_actions_worker.py')], cwd=repo,
    env={**__import__('os').environ, 'PYTHONPATH': str(repo)}, capture_output=True, text=True, timeout=900)
(out / 'CPU_actions_stdout.txt').write_text(process.stdout)
(out / 'CPU_actions_stderr.txt').write_text(process.stderr)
assert process.returncode == 0, process.stderr[-12000:]
action_cpu_meta = json.loads((out / 'CPU_actions_execution.json').read_text())
print(json.dumps(action_cpu_meta, indent=2))
'''))
    cells.append(nbformat.v4.new_code_cell('''import shutil
import difflib

# 원본은 수정하지 않습니다. 12×10 Galaxy에서 기존 11×10 연산을 실행할 복사본만 만듭니다.
action_port = out / 'galaxy_port'
shutil.copytree(root / 'port/code', action_port / 'code', ignore=shutil.ignore_patterns('__pycache__'))
tracer_path = action_port / 'code/models/experimental/gr00t/tt/tracer.py'
original = tracer_path.read_text()
assert original.count('if grid != EXPECTED_COMPUTE_GRID:') == 1
changed = original.replace('if grid != EXPECTED_COMPUTE_GRID:',
    'if grid not in (EXPECTED_COMPUTE_GRID, (12, 10)):')
tracer_path.write_text(changed)
patch = ''.join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
    fromfile='author/tt/tracer.py', tofile='galaxy_copy/tt/tracer.py'))
(out / 'galaxy_subset.patch').write_text(patch)
print(patch)

action_shared = shared_code.replace("port = root / 'port'", 'port = Path(' + repr(str(action_port)) + ')')
action_npu_code = r"""
import os, sys
os.environ['TT_VISIBLE_DEVICES'] = '6'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
sys.path.insert(0, '/data/s2/minseok/rdt2-assets/evidence/groot_qwen3_live/dependencies')
""" + action_shared + r"""
import subprocess
import ttnn
from models.experimental.gr00t.tt.model import Gr00tTT
from models.experimental.gr00t.tt.policy import TTPolicy
audit_code = "import os,json;from pathlib import Path;print(json.dumps([{'pid':int(p.name),'device':os.path.realpath(f)} for p in Path('/proc').iterdir() if p.name.isdigit() and (p/'fd').exists() for f in (p/'fd').iterdir() if os.path.realpath(f).startswith('/dev/tenstorrent/')]))"
owners = json.loads(subprocess.run(['sudo', '-n', 'python3', '-c', audit_code],
    check=True, capture_output=True, text=True).stdout)
for pid in {row['pid'] for row in owners if row['device'] == '/dev/tenstorrent/6'}:
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(bytes([0]), b' ').decode().strip()
    assert command == '/opt/venvs/tools/bin/python /opt/venvs/tools/bin/tt-smi', (pid, command)
device = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=10000000)
device.enable_program_cache()
opened = sorted({int(Path(os.path.realpath(fd)).name) for fd in Path('/proc/self/fd').iterdir()
    if os.path.realpath(fd).startswith('/dev/tenstorrent/')})
assert opened == [6], opened
(out / 'NPU_actions_stage.json').write_text(json.dumps({'stage': 'loading full policy', 'PCI': opened}))
model = Gr00tTT.from_pretrained('n15', embodiment='gr1', device=device,
    policy=TTPolicy(dit_backend='ttnn'), cache_root=out.parent / 'actions_weight_cache',
    embed_gather='host', cq1_uploads=False, num_command_queues=1)
noise_data = json.loads((demo / 'noise.json').read_text())
noise = torch.tensor(noise_data['data'], dtype=torch.float32).reshape(noise_data['shape'])
(out / 'NPU_actions_stage.json').write_text(json.dumps({'stage': 'full policy forward'}))
pred, taps = model.run_untraced(mi, noise=noise, return_taps=False)
decoded = model.decode(pred, observation)
expected = json.loads((demo / 'expected.json').read_text())
actions = torch.cat([decoded[name][0] for name in expected['action_groups']], dim=1)
torch.save({'actions': actions, 'normalized': pred, 'noise': noise}, out / 'NPU_actions.pt')
metadata = {'input_sha256': input_hash, 'encoded_input_sha256': encoded_hash,
    'weight_shard_sha256': shards, 'noise_sha256': hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
    'new_policy_forward_executions': 1, 'opened_PCI': opened, 'compute_grid': [12, 10],
    'operator_grid': [11, 10], 'dit_backend': 'ttnn', 'embed_gather': 'host',
    'local_change': 'executor grid guard additionally permits 12x10; operator configs unchanged',
    'source_sha256': source_hashes, 'timing': model.timing}
model.release()
ttnn.close_device(device)
(out / 'NPU_actions_execution.json').write_text(json.dumps(metadata, indent=2))
(out / 'NPU_actions_stage.json').write_text(json.dumps({'stage': 'complete'}))
"""
(out / 'NPU_actions_worker.py').write_text(action_npu_code)
process = subprocess.run([str(repo / '.venv-train/bin/python'), str(out / 'NPU_actions_worker.py')],
    cwd=repo, capture_output=True, text=True, timeout=1200)
(out / 'NPU_actions_stdout.txt').write_text(process.stdout)
(out / 'NPU_actions_stderr.txt').write_text(process.stderr)
assert process.returncode == 0, process.stderr[-16000:]
action_npu_meta = json.loads((out / 'NPU_actions_execution.json').read_text())
print(json.dumps({key: value for key, value in action_npu_meta.items() if key != 'source_sha256'}, indent=2))
'''))
    cells.append(nbformat.v4.new_code_cell('''action_cpu = torch.load(out / 'CPU_actions.pt', weights_only=True)
action_npu = torch.load(out / 'NPU_actions.pt', weights_only=True)
for key in ['input_sha256', 'encoded_input_sha256', 'weight_shard_sha256', 'noise_sha256']:
    assert action_cpu_meta[key] == action_npu_meta[key], key
assert torch.equal(action_cpu['noise'], action_npu['noise'])
action_metrics = metrics(action_cpu['actions'], action_npu['actions'])
action_metrics['MSE(rad²)'] = float((action_cpu['actions'].double()-action_npu['actions'].double()).square().mean())
display(pd.DataFrame([{'범위': '저자 p150 데모 1건 / 기본 megakernel', 'PCC': .99998, '최대 절대차(rad)': .030},
    {'범위': '이번 Galaxy 6번 데모 1건 / TTNN', 'PCC': action_metrics['PCC'],
    '최대 절대차(rad)': action_metrics['최대 절대차']}]))
display(pd.DataFrame([action_metrics]))
display(pd.DataFrame({'CPU(rad)': action_cpu['actions'][0].numpy(), 'NPU(rad)': action_npu['actions'][0].numpy()}))
(out / 'actions_comparison.json').write_text(json.dumps({'scope': 'one demo, fresh full CPU/NPU policy, identical explicit noise; no rollout',
    'CPU': action_cpu_meta, 'NPU': action_npu_meta, 'ours': action_metrics,
    'author_p150_demo': {'PCC': .99998, 'max_abs_rad': .030,
        'source': 'https://huggingface.co/changh95/GR00T-N1.5-3B-p150#expected-performance'},
    'different_hardware_and_action_head_backend': True}, ensure_ascii=False, indent=2))
print('과거 NPU 출력을 사용하지 않은 실제 CPU/NPU 행동값 비교입니다. rollout 성공률은 측정하지 않았습니다.')
'''))
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12'}})
    for cell in cells:
        if cell.cell_type == 'code':
            compile(cell.source, '<notebook>', 'exec')
    draft = Path('/data/s2/minseok/rdt2-assets/evidence/groot_qwen3_live/draft.ipynb')
    draft.parent.mkdir(exist_ok=True)
    nbformat.write(notebook, draft)
    NotebookClient(notebook, timeout=1800, kernel_name='python3',
        resources={'metadata': {'path': str(repo)}}).execute()
    nbformat.validate(notebook)
    output = repo / 'notebooks/groot_qwen3_cpu_npu_live_ko.ipynb'
    nbformat.write(notebook, output)
    rendered, _ = HTMLExporter().from_notebook_node(notebook)
    output.with_suffix('.html').write_text(rendered)
    print(json.dumps({'notebook': str(output), 'executed_code_cells': 8, 'actual_NPU_execution': True}))


if __name__ == '__main__':
    main()
