"""Build and execute the Qwen KV notebook with concise Korean comments."""
import ast
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    repo = Path('/workspace/workspace/RDT2')
    cells = []
    cells.append(nbformat.v4.new_markdown_cell(r'''# Qwen K/V 층별 오차 — 핵심 연산에 한국어 주석

**무엇을 비교하나?** RDT2의 Qwen2.5-VL 앞 14개 언어층이 만든 K/V 중간 특징입니다.
K는 attention에서 참고할 정보를 고르는 데 쓰이고, V는 가중합으로 전달할 정보를 담습니다. 로봇 행동값이나 성공률이 아닙니다.

- **지금 실행:** 동일한 실제 증강 입력 1건으로 CPU 모델 추론을 재실행하고, 원래 CPU K/V와 28개 모두 직접 비교합니다.
- **저장된 NPU 측정:** 2026-11-16 실제 실행의 층별 K/V 오차 JSON과 원래 학습 로그를 검증해 표·그래프로 출력합니다.
- **지금 실행하지 않음:** 새 NPU 모델 추론. 당시 NPU 원시 텐서가 남아 있지 않아 당시 오차를 원소별로 재계산할 수 없습니다.
- 원시 CPU/NPU 텐서가 있을 때 사용할 **실제 비교 함수**도 포함합니다. 현재는 CPU 재현 검사에서 그 함수를 실행합니다.

\[
E_{\ell,K/V}(\%)=100\frac{\|X_{NPU}-X_{CPU}\|_2}{\|X_{CPU}\|_2}
\]

텐서의 모든 축을 펼쳐 계산한 상대 L2 오차입니다. **모든 원소의 오차가 이 비율 이내라는 의미는 아닙니다.**
'''))
    cells.append(nbformat.v4.new_code_cell('''from pathlib import Path
import sys
repo = Path('/workspace/workspace/RDT2')
sys.path.insert(0, str(repo))
from tenstorrent.offline_devices import deny_npu_access

# 진행 중인 NPU 학습과 독립적으로 CPU 진단만 실행합니다.
deny_npu_access()
import hashlib
import json
import subprocess
import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import Image, display
torch.set_num_threads(4)
root = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
out = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_kv_layer_error_ko_20261117')
out.mkdir(exist_ok=True)
measurement_path = root / 'native_rotary_feature_comparison.json'
measurement = json.loads(measurement_path.read_text())

# NPU 쪽 수치는 새 실행 결과가 아니라 보존된 실제 측정값입니다.
measured = {(r['layer'], r['kind']): r for r in measurement['corrected']}
assert set(measured) == {(layer, kind) for layer in range(14) for kind in ['K', 'V']}
print('NPU 측정 통계 원본:', measurement_path)
print('측정 파일 SHA256:', hashlib.sha256(measurement_path.read_bytes()).hexdigest())
print('새 NPU 모델 실행: 0회 / 저장된 실제 NPU 측정 통계를 사용합니다.')
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 1. 같은 입력으로 CPU 모델을 실제 재실행

고정된 `Torch 2.7.1+cpu / Transformers 4.51.3` 환경에서 아래 문자열의 코드를 실행합니다.
모델 로드 후 `.to(BF16)`까지 원래 학습과 일치시켜 RoPE 버퍼의 자료형도 맞춥니다.
입력·가중치·학습 소스를 수정하지 않으며 새 CPU 캐시만 별도 진단 폴더에 저장합니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''cpu_code = r"""
from tenstorrent.offline_devices import deny_npu_access

# 진행 중인 NPU 학습과 독립적으로 CPU 진단만 실행합니다.
deny_npu_access()
from pathlib import Path
import hashlib, json, time
from datetime import datetime, timezone
import torch
import transformers
from transformers import Qwen2_5_VLForConditionalGeneration
torch.set_num_threads(16)
root = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
out = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_kv_layer_error_ko_20261117')
input_path = root / 'inputs/batch_000000001.pt'
batch = torch.load(input_path, weights_only=True, mmap=True)
raw = batch['raw']

# 패딩을 제외하고 실제 입력 토큰만 비교합니다.
valid = raw['attention_mask'][0].bool()
length = int(valid.sum())
grid = raw['image_grid_thw'][:1]
single = {'input_ids': raw['input_ids'][:1, valid], 'attention_mask': torch.ones_like(raw['input_ids'][:1, valid])}
single['image_grid_thw'] = grid
single['pixel_values'] = raw['pixel_values'][:int(grid.prod())]
started = time.monotonic()
model = Qwen2_5_VLForConditionalGeneration.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq', local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa')

# 원래 학습처럼 RoPE 버퍼까지 BF16으로 변환해야 같은 CPU 기준이 됩니다.
model = model.to(dtype=torch.bfloat16).eval().requires_grad_(False)

# 행동 모델에 전달하는 처음 14층의 K/V까지만 계산합니다.
model.model.layers = torch.nn.ModuleList(model.model.layers[:14])
model.lm_head = torch.nn.Identity()
with torch.inference_mode():
    result = model(**single, use_cache=True)
cache = [tuple(t[:, :, -length:].detach().clone() for t in result.past_key_values[layer]) for layer in range(14)]
torch.save(cache, out / 'CPU_cache.pt')
report = {'cache_path': str(out / 'CPU_cache.pt'), 'valid_tokens': length, 'torch': torch.__version__, 'transformers': transformers.__version__}
report['input_sha256'] = hashlib.file_digest(input_path.open('rb'), 'sha256').hexdigest()
report['seconds'] = time.monotonic() - started
report['completed_utc'] = datetime.now(timezone.utc).isoformat()
report['fresh_NPU_executions'] = 0
(out / 'CPU_replay.json').write_text(json.dumps(report, indent=2))
print('CPU_REPLAY_RESULT ' + json.dumps(report))
"""
python = root / 'cpu_env/bin/python'
run = subprocess.run([str(python), '-c', cpu_code], cwd=repo, capture_output=True, text=True, check=True, timeout=120)
records = [line.removeprefix('CPU_REPLAY_RESULT ') for line in run.stdout.splitlines() if line.startswith('CPU_REPLAY_RESULT ')]
assert len(records) == 1
cpu_run = json.loads(records[0])
print('CPU 실행 환경:', cpu_run['torch'], '/ Transformers', cpu_run['transformers'])
print('CPU 실행 완료 UTC:', cpu_run['completed_utc'])
print('모델 로드 및 추론 시간:', round(cpu_run['seconds'], 3), '초')
print('유효 토큰 수:', cpu_run['valid_tokens'], '/ 새 NPU 실행:', cpu_run['fresh_NPU_executions'])
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 2. 원시 텐서에서 오차를 계산하는 실제 함수

이 함수는 숫자를 미리 넣어 출력하는 함수가 아닙니다. 전달받은 두 텐서에서 상대 L2·최대 절대차·RMSE를 직접 계산합니다.
이번에는 새 CPU와 원래 CPU를 비교해 코드 및 기준 텐서의 재현성을 검사합니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''def compare_tensor(cpu_tensor, candidate_tensor):
    cpu = cpu_tensor.detach().cpu().double()
    candidate = candidate_tensor.detach().cpu().double()
    assert cpu.shape == candidate.shape
    assert torch.isfinite(cpu).all() and torch.isfinite(candidate).all()
    cpu_l2 = cpu.norm()
    assert cpu_l2 > 0
    difference = candidate - cpu

    # 상대 L2는 개별 원소의 백분율이 아니라 텐서 전체 크기로 정규화한 오차입니다.
    relative_l2 = difference.norm() / cpu_l2
    rmse = difference.square().mean().sqrt()
    cpu_rms = cpu.square().mean().sqrt()
    assert torch.allclose(relative_l2, rmse / cpu_rms, atol=1e-12, rtol=1e-12)
    return {'relative_l2_percent': float(relative_l2 * 100), 'max_abs': float(difference.abs().max()), 'RMSE': float(rmse), 'CPU_RMS': float(cpu_rms), 'exact': torch.equal(cpu, candidate)}

# CPU의 왼쪽 패딩과 NPU의 오른쪽 패딩을 제외하고 같은 토큰 위치를 비교합니다.
def compare_cache(cpu_cache, candidate_cache, length):
    assert len(cpu_cache) >= 14 and len(candidate_cache) >= 14
    rows = []
    for layer in range(14):
        for index, kind in enumerate(['K', 'V']):
            cpu = cpu_cache[layer][index][:, :, -length:]
            candidate = candidate_cache[layer][index][:, :, :length]
            values = compare_tensor(cpu, candidate)
            rows.append({'층': layer + 1, '종류': kind, **values})
    return rows
fresh_cpu = torch.load(cpu_run['cache_path'], weights_only=True, mmap=True)
original_batch = torch.load(root / 'inputs/batch_000000001.pt', weights_only=True, mmap=True)
original_cpu = original_batch['cpu_diagnostic_first_sample_cache']

# 먼저 새 CPU 결과가 원래 CPU 기준과 완전히 일치하는지 검증합니다.
cpu_check = compare_cache(original_cpu, fresh_cpu, cpu_run['valid_tokens'])
assert len(cpu_check) == 28 and all(row['exact'] for row in cpu_check)
display(pd.DataFrame(cpu_check))
print('CPU 재현 검사: 28개 K/V 모두 값 완전 일치, 상대 L2 오차 0%')
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 3. 원래 NPU 측정 로그를 검증하고 층별 증가·감소를 계산

아래 표의 NPU 수치는 **원래 실측 JSON에서 읽은 값**입니다. 원래 학습 로그에 기록된 최대값과도 대조합니다.
차이 열은 백분율의 차이이므로 단위가 **퍼센트포인트(%p)**입니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''# NPU 측정 JSON의 최대 오차를 원본 학습 로그와 교차 확인합니다.
log_lines = [line for line in (root / 'native_training.log').read_text().splitlines() if line.startswith('ROTARY_FEATURE_COMPARISON ')]
assert len(log_lines) == 1
logged = json.loads(log_lines[0].removeprefix('ROTARY_FEATURE_COMPARISON '))
assert logged['corrected_max_KV_NRMSE'] == measurement['corrected_max_KV_NRMSE']
k_error = [measured[layer, 'K']['NRMSE'] * 100 for layer in range(14)]
v_error = [measured[layer, 'V']['NRMSE'] * 100 for layer in range(14)]

# 인접 층의 백분율 차이이므로 증감 단위는 퍼센트포인트입니다.
k_delta = [float('nan')] + [k_error[i] - k_error[i - 1] for i in range(1, 14)]
v_delta = [float('nan')] + [v_error[i] - v_error[i - 1] for i in range(1, 14)]
table = pd.DataFrame({'언어층': range(1, 15), 'K 오차(%)': k_error, 'V 오차(%)': v_error, 'K 증감(%p)': k_delta, 'V 증감(%p)': v_delta})
display(table.style.format({'K 오차(%)': '{:.6f}', 'V 오차(%)': '{:.6f}', 'K 증감(%p)': '{:+.6f}', 'V 증감(%p)': '{:+.6f}'}, na_rep='이전 층 없음'))

# 전반적인 증가 경향과 매 층 증가 여부를 구분해 검사합니다.
v_increases = all(v_error[i] > v_error[i - 1] for i in range(1, 14))
k_increases = all(k_error[i] > k_error[i - 1] for i in range(1, 14))
k_decreases = [(i, i + 1) for i in range(1, 14) if k_error[i] < k_error[i - 1]]
print('V는 매 층 증가했는가?', v_increases)
print('K는 매 층 증가했는가?', k_increases)
print('K 오차가 감소한 구간:', k_decreases)
print('V 상대오차 비율: 첫 층 대비 마지막 층', round(v_error[-1] / v_error[0], 4), '배')
table.to_csv(repo / 'notebooks/qwen_kv_layer_error_historical_ko.csv', index=False)
'''))
    cells.append(nbformat.v4.new_code_cell('''# 원래 NPU 실측의 층별 상대 오차를 시각화합니다.
fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
layers = list(range(1, 15))
ax.plot(layers, k_error, 'o-', color='#2864a6', label='K cache')
ax.plot(layers, v_error, 'o-', color='#ba4b36', label='V cache')
ax.set_xticks(layers)
ax.set(xlabel='Language layer (1-based)', ylabel='Relative L2 error (%)', title='Saved actual NPU vs CPU measurements: one input')
ax.set_ylim(0, 2.2)
ax.grid(alpha=0.2)
ax.legend(frameon=False)
ax.spines[['top', 'right']].set_visible(False)
fig.savefig('qwen_kv_layer_error_historical_ko.png', dpi=180)
fig.savefig('qwen_kv_layer_error_historical_ko.svg')
plt.close(fig)
display(Image(filename='qwen_kv_layer_error_historical_ko.png'))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 4. 1.964806%의 구체적인 의미

`[1, 4, 410, 128]`은 **입력 1개 × KV head 4개 × 토큰 410개 × head 차원 128개**입니다.
14번째 층 V가 **28개 텐서의 상대 L2 오차 중 최대**이며, 최대 원소 절대차와는 다른 지표입니다.

아래 CPU 값의 RMS는 새 원시 CPU 텐서에서 직접 계산합니다.
**역산 RMSE는 보존된 NPU 오차 비율에 CPU RMS를 곱한 값**입니다. NPU 원시 텐서로 새로 계산한 RMSE라고 해석하면 안 됩니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''worst_key = max(measured, key=lambda key: measured[key]['NRMSE'])
worst = measured[worst_key]
assert worst_key == (13, 'V')
cpu_v = fresh_cpu[13][1].double()
cpu_rms = float(cpu_v.square().mean().sqrt())

# 저장된 비율에서 역산한 값이며, 원시 NPU 텐서로 새로 계산한 RMSE는 아닙니다.
implied_rmse = worst['NRMSE'] * cpu_rms
print('최대 오차 위치: 14번째 언어층 V / cache[13][1]')
print('실제 CPU 텐서 shape:', list(cpu_v.shape), '/ 원소 수:', cpu_v.numel())
print('실제 CPU V의 RMS:', cpu_rms)
print('저장된 비율에서 역산한 RMSE:', implied_rmse)
print('계산식: 100 ×', implied_rmse, '/', cpu_rms, '=', worst['NRMSE'] * 100, '%')
print('별도 기록된 최대 원소 절대차:', worst['max_abs'])
print('실제 CPU 값 범위:', float(cpu_v.min()), '~', float(cpu_v.max()))
print('실제 CPU 첫 토큰/head0의 앞 8값:', cpu_v[0, 0, 0, :8].tolist())
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 5. 원시 NPU 캐시가 보존되면 같은 함수로 직접 비교

아래 셀은 **NPU 추론 실행 코드가 아닙니다.** 이미 보존된 원시 NPU 텐서 파일을 CPU에서 읽어 비교하는 코드입니다.
입력 파일 해시까지 일치하는 원시 캐시가 있어야 실행합니다. 현재는 해당 파일이 없어 미실행 사실을 출력합니다.
파일이 없다면 가짜 NPU 값이나 원소별 오차를 만들지 않습니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''npu_raw_path = out / 'NPU_cache.pt'
print('원시 NPU 캐시 파일 존재:', npu_raw_path.exists())

# 원시 NPU 캐시가 없으면 직접 비교를 실행한 것처럼 표시하지 않습니다.
if npu_raw_path.exists():
    npu_record = torch.load(npu_raw_path, weights_only=True, mmap=True)
    assert npu_record['input_sha256'] == cpu_run['input_sha256']
    native_rows = compare_cache(fresh_cpu, npu_record['cache'], cpu_run['valid_tokens'])
    display(pd.DataFrame(native_rows))
else:
    print('원시 NPU 텐서가 없어 새 CPU/NPU 원소별 비교를 실행하지 않았습니다.')
    print('위 NPU 표와 그래프는 원래 실측 JSON·로그를 검증해 재현한 출력입니다.')
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 이 출력에서 확인된 범위

- 이 입력에서 **V의 상대 오차 비율은 14개 층 모두 증가**합니다. K는 증가와 감소를 반복합니다.
- 첫 언어층 V에 이미 0.7437% 차이가 있으므로, 14번째 층에서 갑자기 문제가 생긴 것은 아닙니다.
- 같은 층의 V는 그 층의 attention보다 앞에서 만들어집니다. 첫 V 차이의 원인은 비전 출력·결합 임베딩·첫 정규화·V 투영부터 분리해야 합니다.
- 상대 오차의 증가만으로 기존 오차 전파와 각 연산의 추가 오차를 구분할 수는 없습니다. 층마다 CPU 특징의 규모도 다릅니다.
- 1건의 중간 특징 비교로 모든 입력의 오차, 로봇 성공률, 커널 버그 여부를 확정할 수 없습니다.
'''))
    for index, cell in enumerate(cells):
        assert '\x0c' not in cell.source and '\r' not in cell.source
        if cell.cell_type != 'code':
            continue
        ast.parse(cell.source)
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
        'scope': 'fresh CPU model replay; stored actual NPU metrics; no fresh NPU inference',
        'comments': 'Concise Korean comments on key operations'})
    output = repo / 'notebooks/qwen_kv_layer_error_historical_ko.ipynb'
    NotebookClient(notebook, timeout=150, kernel_name='python3', resources={'metadata': {'path': str(output.parent)}}).execute()
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert all(cell.execution_count is not None for cell in code_cells)
    assert not any(item.output_type == 'error' for cell in code_cells for item in cell.outputs)
    nbformat.validate(notebook)
    nbformat.write(notebook, output)
    rendered, _ = HTMLExporter().from_notebook_node(notebook)
    output.with_suffix('.html').write_text(rendered)
    print(json.dumps({'notebook': str(output), 'executed_cells': len(code_cells),
                      'comment_style': 'concise Korean comments on key operations', 'errors': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
