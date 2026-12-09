"""Execute the pinned pi0.5 CPU reference and Galaxy single-chip port on PCI6."""
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    repo = Path('/workspace/workspace/RDT2')
    cells = [nbformat.v4.new_markdown_cell('''# π0.5: 실제 CPU·NPU 추론값 비교

Run All은 **CPU와 물리 NPU 6번을 새로 실행**합니다. 저장된 저자 NPU 출력이나 과거 오차 로그를 비교값으로 사용하지 않습니다.

- 포트: `changh95/pi05-base-bh-galaxy@92e1864fc0f369124a29017c972f3bf053fc1d63`.
- 가중치: `lerobot/pi05_libero@a217bfd3b14673cf2ce597e69997ab21866438dd`, 같은 FP32 safetensors를 양쪽에서 읽습니다. NPU 내부의 변환·계산 정밀도는 포트 설정을 따릅니다.
- CPU: 저자가 제공한 FP32 PyTorch reference. NPU: Galaxy single-chip multi-config megakernel, 12×10 Tensix dispatch.
- 동일한 LIBERO 관측 24건, 2개 영상, 토큰·마스크·초기 잡음, action horizon 10, Euler 10회입니다.
- CPU/NPU 입력과 체크포인트 해시가 일치해야 비교합니다. 5번에서 진행 중인 학습은 유지합니다.
- 고정 관측에 대한 행동값 비교입니다. 새 시뮬레이터 rollout이나 학습 실험은 아닙니다.

상대 L2(%) = `100 × norm(NPU − CPU) / norm(CPU)`.
''')]
    cells.append(nbformat.v4.new_code_cell('''from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import Image, display

repo = Path('/workspace/workspace/RDT2')
root = Path('/data/s2/minseok/rdt2-assets/reference/changh95/comparison_20261117')
port = root / 'pi05-base-bh-galaxy'
assets = root / 'cpu_validation'
permission = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_groot_repair_20261117/additional_device_authorization.json')
assert json.loads(permission.read_text())['user_authorized_PCI'] == 6
out = Path('/data/s2/minseok/rdt2-assets/evidence/pi05_live') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
out.mkdir(parents=True)
sys.path.insert(0, str(port / 'eval'))
import pi05_policy_server as author

# 저자의 전처리를 한 번 수행하고 양쪽에 완전히 같은 배열을 전달합니다.
processor = author.Pi05Processor(profile='libero',
    norm_stats=author.load_norm_stats(assets / 'assets/pi05_libero_norm_stats.json'),
    tokenizer=author.PaligemmaTokenizer(assets / 'assets/paligemma_tokenizer.model', 32), horizon=10, seed=0)
observations = np.load(port / 'data/obs.npz', allow_pickle=False)
prepared = []
for index in range(24):
    obs = {'observation/image': observations['image'][index],
        'observation/wrist_image': observations['wrist_image'][index],
        'observation/state': observations['state'][index], 'prompt': str(observations['prompt'][index]),
        'noise_seed': int(observations['noise_seed'][index])}
    prepared.append(processor.preprocess(obs))
inputs = {name: np.stack([getattr(pre, name) for pre in prepared])
    for name in ['tokens', 'mask', 'state', 'noise']}
inputs.update({f'image_{camera}': np.stack([pre.images[camera] for pre in prepared]) for camera in range(2)})
inputs['prompt'] = observations['prompt']
inputs['noise_seed'] = observations['noise_seed']
np.savez_compressed(out / 'inputs.npz', **inputs)
print('이번 실행 폴더:', out)
print('관측 수:', len(prepared), '/ 잡음:', inputs['noise'].shape)

# 두 별도 프로세스에서 그대로 사용하는 입력·가중치 검증 코드입니다.
shared_code = r"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys, time
import numpy as np
import torch
out = Path(__OUTPUT__)
root = Path('/data/s2/minseok/rdt2-assets/reference/changh95/comparison_20261117')
port = root / 'pi05-base-bh-galaxy'
assets = root / 'cpu_validation'
sys.path.insert(0, str(port / 'eval'))
import pi05_policy_server as author
torch.set_num_threads(16)
torch.set_grad_enabled(False)
data = np.load(out / 'inputs.npz', allow_pickle=False)
input_hash = hashlib.file_digest((out / 'inputs.npz').open('rb'), 'sha256').hexdigest()
weight_hash = hashlib.file_digest((assets / 'weights/model.safetensors').open('rb'), 'sha256').hexdigest()
assert weight_hash == '21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4'
processor = author.Pi05Processor(profile='libero',
    norm_stats=author.load_norm_stats(assets / 'assets/pi05_libero_norm_stats.json'),
    tokenizer=author.PaligemmaTokenizer(assets / 'assets/paligemma_tokenizer.model', 32), horizon=10, seed=0)
normalised, actions, times = [], [], []
""".replace('__OUTPUT__', repr(str(out)))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## CPU 순전파

CPU 프로세스는 `/dev/tenstorrent` 접근을 차단합니다. 저자 reference의 실제 `forward_inference`를 관측마다 호출하며, 초기 잡음은 공통 입력의 배열로 고정합니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''cpu_code = r"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()
""" + shared_code + r"""
backend = author.TorchBackend(assets / 'weights', 10, 10, port / 'code', 0, threads=16)
assert sys.modules['ttnn'] is None
for index in range(len(data['tokens'])):
    pre = author.Preprocessed(images=[data[f'image_{camera}'][index] for camera in range(2)],
        tokens=data['tokens'][index], mask=data['mask'][index], state=data['state'][index],
        noise=data['noise'][index], n_tokens=int(data['mask'][index].sum()),
        noise_seed=int(data['noise_seed'][index]), prompt=str(data['prompt'][index]))
    start = time.monotonic()
    value = backend.infer(pre)
    times.append(time.monotonic() - start)
    normalised.append(value[0]); actions.append(processor.postprocess(value))
    print('CPU', index + 1, times[-1], flush=True)
np.savez_compressed(out / 'CPU_raw.npz', norm=np.stack(normalised), actions=np.stack(actions))
metadata = {'backend': backend.info, 'input_sha256': input_hash, 'weight_sha256': weight_hash,
    'new_forward_executions': len(normalised), 'NPU_access_denied': True, 'seconds': times,
    'completed_utc': datetime.now(timezone.utc).isoformat()}
(out / 'CPU_execution.json').write_text(json.dumps(metadata, indent=2))
print('EXECUTION_RESULT ' + json.dumps(metadata))
"""
(out / 'CPU_worker.py').write_text(cpu_code)
cpu_process = subprocess.run([sys.executable, str(out / 'CPU_worker.py')], cwd=repo,
    env={**__import__('os').environ, 'PYTHONPATH': str(repo)}, capture_output=True, text=True, timeout=1200)
(out / 'CPU_stdout.txt').write_text(cpu_process.stdout)
(out / 'CPU_stderr.txt').write_text(cpu_process.stderr)
assert cpu_process.returncode == 0, cpu_process.stderr
cpu_meta = json.loads((out / 'CPU_execution.json').read_text())
print(json.dumps(cpu_meta, ensure_ascii=False, indent=2))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## NPU 순전파

`TT_VISIBLE_DEVICES=6`은 TTNN import 전에 적용합니다. 실제 열린 PCI 번호를 검사한 뒤, 전체 vision → prefix → 10-step action expert를 장치의 megakernel로 실행합니다. 입력을 CPU 모델 출력으로 대체하지 않습니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''npu_code = r"""
import os
os.environ['TT_VISIBLE_DEVICES'] = '6'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
os.environ['PI05_DISPATCH'] = 'galaxy'
""" + shared_code + r"""
import subprocess
sys.path.insert(0, str(port / 'code'))
import ttnn
from models.experimental.pi0.common.configs import PI0ModelConfig
from models.experimental.pi0.common.weight_loader import PI0WeightLoader
from models.experimental.pi0.tt.ttnn_pi05_model import PI05MegakernelTTNN, open_pi05_device

# 6번에서 다른 계산 작업이 실행 중이면 중단합니다. 모니터링 tt-smi만 허용합니다.
audit_code = "import os,json;from pathlib import Path;print(json.dumps([{'pid':int(p.name),'device':os.path.realpath(f)} for p in Path('/proc').iterdir() if p.name.isdigit() and (p/'fd').exists() for f in (p/'fd').iterdir() if os.path.realpath(f).startswith('/dev/tenstorrent/')]))"
owners = json.loads(subprocess.run(['sudo', '-n', 'python3', '-c', audit_code],
    check=True, capture_output=True, text=True).stdout)
for pid in {row['pid'] for row in owners if row['device'] == '/dev/tenstorrent/6'}:
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(bytes([0]), b' ').decode().strip()
    assert command == '/opt/venvs/tools/bin/python /opt/venvs/tools/bin/tt-smi', (pid, command)
(out / 'before_open_owners.json').write_text(json.dumps(owners, indent=2))
device = open_pi05_device(0)
opened = sorted({int(Path(os.path.realpath(fd)).name) for fd in Path('/proc/self/fd').iterdir()
    if os.path.realpath(fd).startswith('/dev/tenstorrent/')})
assert opened == [6], opened
grid = device.compute_with_storage_grid_size()
(out / 'NPU_stage.json').write_text(json.dumps({'stage': 'building model', 'PCI': opened}))
config = PI0ModelConfig(pi05=True, action_horizon=10, num_denoising_steps=10, num_cameras=2)
model = PI05MegakernelTTNN(config, PI0WeightLoader(assets / 'weights'), device)
description = author._jsonable(model.describe())
for index in range(len(data['tokens'])):
    start = time.monotonic()
    value = model.sample_actions(
        images=[torch.from_numpy(data[f'image_{camera}'][index]) for camera in range(2)],
        img_masks=[torch.ones(1, dtype=torch.bool) for _ in range(2)],
        lang_tokens=torch.from_numpy(data['tokens'][index]),
        lang_masks=torch.from_numpy(data['mask'][index]),
        noise=torch.from_numpy(data['noise'][index])).float().numpy()
    times.append(time.monotonic() - start)
    assert value.shape == (1, 10, 32) and np.isfinite(value).all()
    normalised.append(value[0]); actions.append(processor.postprocess(value))
    np.savez_compressed(out / 'NPU_partial.npz', norm=np.stack(normalised), actions=np.stack(actions))
    (out / 'NPU_stage.json').write_text(json.dumps({'stage': 'inference', 'completed': index + 1}))
    print('NPU', index + 1, times[-1], flush=True)
np.savez_compressed(out / 'NPU_raw.npz', norm=np.stack(normalised), actions=np.stack(actions))
model.close()
ttnn.close_device(device)
metadata = {'backend': 'PI05MegakernelTTNN Galaxy single-chip', 'model': description,
    'opened_PCI': opened, 'compute_grid': [grid.x, grid.y],
    'input_sha256': input_hash, 'weight_sha256': weight_hash,
    'new_forward_executions': len(normalised), 'seconds': times, 'device_closed': True,
    'completed_utc': datetime.now(timezone.utc).isoformat()}
(out / 'NPU_execution.json').write_text(json.dumps(metadata, indent=2))
print('EXECUTION_RESULT ' + json.dumps(metadata))
"""
(out / 'NPU_worker.py').write_text(npu_code)
npu_process = subprocess.run([str(repo / '.venv-train/bin/python'), str(out / 'NPU_worker.py')],
    cwd=repo, capture_output=True, text=True, timeout=1200)
(out / 'NPU_stdout.txt').write_text(npu_process.stdout)
(out / 'NPU_stderr.txt').write_text(npu_process.stderr)
assert npu_process.returncode == 0, npu_process.stderr[-16000:]
npu_meta = json.loads((out / 'NPU_execution.json').read_text())
print(json.dumps(npu_meta, ensure_ascii=False, indent=2))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 이번에 새로 계산한 행동값 오차

`normalized7`은 로봇이 사용하는 7개 행동 채널의 모델 출력, `normalized32`는 패딩 채널을 포함한 전체 출력입니다. `actions7`은 같은 역정규화를 적용한 실제 행동 공간 값이며 채널별 단위가 섞여 있습니다. 첫 호출 시간에는 JIT·trace 준비가 포함됩니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''cpu = np.load(out / 'CPU_raw.npz', allow_pickle=False)
npu = np.load(out / 'NPU_raw.npz', allow_pickle=False)
for key in ['input_sha256', 'weight_sha256', 'new_forward_executions']:
    assert cpu_meta[key] == npu_meta[key], key
assert npu_meta['opened_PCI'] == [6]

def metrics(reference, actual):
    reference, actual = reference.astype(np.float64).ravel(), actual.astype(np.float64).ravel()
    assert reference.shape == actual.shape and np.isfinite(actual).all()
    delta = actual - reference
    return {'상대 L2(%)': float(np.linalg.norm(delta) / np.linalg.norm(reference) * 100),
        '최대 절대차': float(np.abs(delta).max()), 'RMSE': float(np.sqrt(np.mean(delta ** 2))),
        'PCC': float(np.corrcoef(reference, actual)[0, 1]), '완전 일치': bool(np.array_equal(reference, actual))}

rows = []
for index in range(24):
    for kind, reference, actual in [('normalized7', cpu['norm'][index, :, :7], npu['norm'][index, :, :7]),
        ('normalized32', cpu['norm'][index], npu['norm'][index]),
        ('actions7', cpu['actions'][index], npu['actions'][index])]:
        rows.append({'관측': index, '대상': kind, **metrics(reference, actual)})
table = pd.DataFrame(rows)
display(table)
summary = table.groupby('대상').agg({'상대 L2(%)': ['mean', 'max'], 'PCC': ['mean', 'min'], '최대 절대차': 'max'})
display(summary)
display(pd.DataFrame({'CPU 첫 관측': cpu['norm'][0, 0, :7], 'NPU 첫 관측': npu['norm'][0, 0, :7],
    '차이': npu['norm'][0, 0, :7] - cpu['norm'][0, 0, :7]}))
table.to_csv(repo / 'notebooks/pi05_cpu_npu_live_ko.csv', index=False)
report = {'scope': 'fresh CPU and PCI6 NPU inference on 24 fixed observations; no rollout',
    'CPU': cpu_meta, 'NPU': npu_meta, 'rows': rows, 'historical_NPU_outputs_used': False}
(out / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
print('CPU·NPU 모두 이번에 새로 실행한 관측 수:', cpu_meta['new_forward_executions'])
print('동일 입력·체크포인트 해시 검증 완료 / 결과 폴더:', out)
'''))
    cells.append(nbformat.v4.new_code_cell('''figure, axes = plt.subplots(1, 2, figsize=(12, 4))
for kind in ['normalized7', 'normalized32']:
    subset = table[table['대상'] == kind]
    axes[0].plot(subset['관측'], subset['상대 L2(%)'], marker='.', label=kind)
axes[0].set(xlabel='Observation', ylabel='Relative L2 error (%)', title='Fresh CPU vs NPU: 24 observations')
axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].plot(cpu['norm'][0, :, 0], label='CPU')
axes[1].plot(npu['norm'][0, :, 0], '--', label='NPU')
axes[1].set(xlabel='Action timestep', ylabel='Normalized action channel 0', title='Observation 0')
axes[1].legend(); axes[1].grid(alpha=.3)
figure.tight_layout()
figure.savefig(repo / 'notebooks/pi05_cpu_npu_live_ko.png', dpi=160)
display(Image(filename=str(repo / 'notebooks/pi05_cpu_npu_live_ko.png')))
plt.close(figure)
'''))
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12'}})
    for cell in cells:
        if cell.cell_type == 'code':
            compile(cell.source, '<notebook>', 'exec')
    draft = Path('/data/s2/minseok/rdt2-assets/evidence/pi05_live/draft.ipynb')
    draft.parent.mkdir(exist_ok=True)
    nbformat.write(notebook, draft)
    NotebookClient(notebook, timeout=1800, kernel_name='python3',
        resources={'metadata': {'path': str(repo)}}).execute()
    nbformat.validate(notebook)
    output = repo / 'notebooks/pi05_cpu_npu_live_ko.ipynb'
    nbformat.write(notebook, output)
    rendered, _ = HTMLExporter().from_notebook_node(notebook)
    output.with_suffix('.html').write_text(rendered)
    print(json.dumps({'notebook': str(output), 'executed_code_cells': 5, 'actual_NPU_execution': True}))


if __name__ == '__main__':
    main()
