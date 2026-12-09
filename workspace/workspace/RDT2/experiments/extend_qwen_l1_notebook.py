"""Calculate L1/MAE from the actual paired Qwen forward tensors, without rerunning devices."""
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    repo = Path('/workspace/workspace/RDT2')
    path = repo / 'notebooks/qwen_kv_layer_error_ko.ipynb'
    notebook = nbformat.read(path, as_version=4)
    code = r'''from pathlib import Path
import json
import torch
import pandas as pd
from IPython.display import display

repo = Path('/workspace/workspace/RDT2')
# 별도의 추가 계산으로 실행할 때는 기존 실제 순전파 결과를 사용합니다.
# Run All에서 앞의 CPU/NPU 셀을 새로 실행했다면 그 실행의 out을 사용합니다.
if 'out' not in globals():
    out = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_kv_live/20261117T062906_092710Z')
torch.set_num_threads(4)
cpu_result = torch.load(out / 'CPU_raw.pt', weights_only=True, mmap=True)
npu_result = torch.load(out / 'NPU_raw.pt', weights_only=True, mmap=True)
for key in ['run_id', 'input_sha256', 'weight_sha256', 'weight_count', 'valid_tokens']:
    assert cpu_result['metadata'][key] == npu_result['metadata'][key], key
length = cpu_result['metadata']['valid_tokens']
l1_rows = []
for layer in range(14):
    tensors = [('Q (RoPE 전)', cpu_result['q_before_rope'][layer], npu_result['q_before_rope'][layer]),
        ('Q (RoPE 후)', cpu_result['q_after_rope'][layer], npu_result['q_after_rope'][layer]),
        ('K', cpu_result['cache'][layer][0], npu_result['cache'][layer][0]),
        ('V', cpu_result['cache'][layer][1], npu_result['cache'][layer][1])]
    for kind, cpu_raw, npu_raw in tensors:
        cpu, npu = cpu_raw[:, :, -length:].double(), npu_raw[:, :, :length].double()
        assert cpu.shape == npu.shape and torch.isfinite(cpu).all() and torch.isfinite(npu).all()
        delta = npu-cpu
        absolute = delta.abs()
        assert cpu.abs().sum() > 0
        l1_rows.append({'층': layer+1, '종류': kind,
            '상대 L1(%)': float(absolute.sum()/cpu.abs().sum()*100),
            'MAE': float(absolute.mean()), 'CPU 평균 절댓값': float(cpu.abs().mean()),
            '상대 L2(%)': float(delta.norm()/cpu.norm()*100),
            'RMSE': float(delta.square().mean().sqrt()), '최대 절대차': float(absolute.max())})
l1_table = pd.DataFrame(l1_rows)
with pd.option_context('display.max_rows', 60, 'display.max_columns', 10):
    display(l1_table)
print('14번째 층:')
display(l1_table[l1_table['층'] == 14])
v_l1 = l1_table[l1_table['종류'] == 'V']['상대 L1(%)'].tolist()
print('V 상대 L1은 매 층 증가했는가?', all(b>a for a,b in zip(v_l1, v_l1[1:])))
print('사용한 실제 순전파 실행:', cpu_result['metadata']['run_id'])
print('추가 순전파 실행 횟수: 0 (같은 원시 텐서로 지표만 추가 계산)')
l1_table.to_csv(repo / 'notebooks/qwen_qkv_l1_l2_ko.csv', index=False)
report = {'run_id': cpu_result['metadata']['run_id'], 'raw_results': str(out),
    'relative_L1_definition': '100 * sum(abs(NPU-CPU)) / sum(abs(CPU))',
    'MAE_definition': 'mean(abs(NPU-CPU))', 'additional_forward_executions': 0,
    'same_input_and_weight_hashes_verified': True, 'results': l1_rows}
(out / 'l1_l2_comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
'''
    section = nbformat.v4.new_markdown_cell('''## 5. 같은 실제 출력으로 상대 L1·MAE 추가 계산

아래 셀은 이전 실제 CPU/NPU 순전파에서 저장한 **원시 Q/K/V 텐서**를 읽어 직접 계산합니다. 과거 통계 로그를 읽거나 NPU를 재실행하지 않습니다. 추가 계산 셀의 출력은 별도 Python 커널에서 실행해 보존했습니다.

- 상대 L1(%) = `100 × sum(abs(NPU − CPU)) / sum(abs(CPU))`
- MAE = `mean(abs(NPU − CPU))`. 특징값과 같은 단위이며 백분율이 아닙니다.
- 상대 L2(%)도 같은 텐서로 다시 계산해 함께 표시합니다.

상대 L1은 원소별 백분율 오차의 평균과 다른 지표입니다. CPU 값이 0에 가까운 원소를 개별적으로 나누지 않습니다.
''')
    section.id = 'qwen-l1-description'
    cell = nbformat.v4.new_code_cell(code)
    cell.id = 'qwen-l1-computation'
    calculation = nbformat.v4.new_notebook(cells=[cell], metadata=notebook.metadata)
    NotebookClient(calculation, timeout=180, kernel_name='python3',
        resources={'metadata': {'path': str(repo)}}).execute()
    assert not any(output.output_type == 'error' for output in calculation.cells[0].outputs)
    notebook.cells = [old for old in notebook.cells if old.id not in [section.id, cell.id]]
    notebook.cells += [section, calculation.cells[0]]
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    rendered, _ = HTMLExporter().from_notebook_node(notebook)
    path.with_suffix('.html').write_text(rendered)
    print(json.dumps({'notebook': str(path), 'L1_calculation_executed': True, 'additional_NPU_forwards': 0}))


if __name__ == '__main__':
    main()
