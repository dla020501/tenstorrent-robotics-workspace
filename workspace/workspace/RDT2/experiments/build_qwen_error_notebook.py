"""Create a portable notebook from the actual saved Qwen comparison evidence."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    repo=Path('/workspace/workspace/RDT2')
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    output=repo/'notebooks/qwen_cpu_npu_error.ipynb'
    registration=json.loads((root/'native_registration.json').read_text())
    evidence={};provenance=[]
    for name in ['native_rotary_feature_comparison.json','official_rotary_metadata_comparison.json']:
        path=root/name;raw=path.read_bytes();evidence[name]=json.loads(raw)
        provenance.append({'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()})
    excerpts=[]
    for relative,start,end in [
        ('tenstorrent/official_recipe_conditioner.py',7,16),
        ('tenstorrent/ttml_qwen_language.py',148,174),
        ('experiments/run_official_recipe_rotary_matched_native.py',90,99),
        ('experiments/run_official_recipe_rotary_matched_native.py',157,177),
        ('tenstorrent/official_recipe_metadata.py',14,29),
    ]:
        path=repo/relative;raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest()
        assert registration['source_sha256'][str(path)]==sha
        lines=raw.decode().splitlines()
        excerpts.append({'path':str(path),'first_line':start,'last_line':min(end,len(lines)),
            'sha256':sha,'matches_registered_training_source':True,
            'code':'\n'.join(f'{index+1:4d}  {lines[index]}' for index in range(start-1,min(end,len(lines))))})
    log=root/'native_training.log'
    log_rows=[{'line_number':i+1,'text':line} for i,line in enumerate(log.read_text().splitlines())
        if line.startswith('ROTARY_FEATURE_COMPARISON ')]
    assert len(log_rows)==1
    evidence['training_log']={'path':str(log),'rows':log_rows,
        'line_sha256':hashlib.sha256(log_rows[0]['text'].encode()).hexdigest()}
    bundle={'captured_utc':datetime.now(timezone.utc).isoformat(),
        'measurement_run_started_utc':registration['started_utc'],
        'measurement_input':'official training batch1 / sample0, actual augmented input; valid tokens only',
        'provenance':provenance,'evidence':evidence,'source_excerpts':excerpts}
    cells=[]
    cells.append(nbformat.v4.new_markdown_cell('''# Qwen CPU·NPU 오차: 실제 로그와 코드 위치

**관측된 가장 앞선 저장 비교 지점은 첫 언어층의 K/V 캐시입니다. 수정 후 V 오차는 0.7437%, 14번째 언어층 V는 1.9648%입니다.**

이 노트북은 2026-11-16 실제 NPU 실행에서 저장한 비교 JSON·로그와, 등록된 학습 소스 해시에 일치하는 코드를 보여줍니다. 추가로 같은 실제 입력의 **CPU 모델 추론을 다시 실행**하여 당시 CPU 기준 텐서를 재현하고, 텐서 크기와 값의 규모를 계산합니다. CPU 재실행 셀에는 이 서버의 모델·입력 파일과 고정 Python 환경이 필요합니다.

- 비교 범위: 공식 예제의 **첫 실제 증강 입력 1건**, 같은 동결 가중치, 유효 토큰, 14개 층의 K/V 각각.
- **새 NPU 실행은 없습니다.** 당시 NPU 원시 특징 텐서는 보존되지 않아, NPU 오차는 저장된 측정 통계와 로그를 대조합니다. 새 CPU 추론 결과와 원래 저장된 CPU 텐서는 직접 비교합니다.
- 가장 앞선 **관측 지점**과 최초 **원인 연산**은 다릅니다. 비전 출력·결합 임베딩·정규화·V 투영의 같은-입력 분리 측정은 이 기록에 없습니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
'''+ '\nbundle = json.loads('+repr(json.dumps(bundle,ensure_ascii=False))+')\n'+'''
feature = bundle["evidence"]["native_rotary_feature_comparison.json"]
rotary = bundle["evidence"]["official_rotary_metadata_comparison.json"]
print("측정 실행 시작 UTC:", bundle["measurement_run_started_utc"])
print("증거 캡처 UTC:", bundle["captured_utc"])
print("입력:", bundle["measurement_input"])
print("NPU: 저장된 실제 측정 통계 재검증 / CPU: 뒤의 셀에서 실제 모델 순전파 재실행")
print("원본 JSON 경로와 SHA256:")
for row in bundle["provenance"]:
    print(row["path"])
    print("  SHA256", row["sha256"])
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 오차가 관측된 코드 위치

```text
증강 영상 → vision.forward → 영상 특징
                             ↓
문자 토큰 → language.embed / ImageTokens → 첫 언어층 입력 x
                             ↓
                  input_layernorm → v_proj → head reshape → V[0]
                             ↓                            ↑
                  Q/K 생성·언어 RoPE              여기서 이미 0.7437%
                             ↓
                  첫 언어층 attention → residual / MLP → 다음 층
                             ↓
                  … → V[13]: 1.9648% → 행동모델에 조건으로 전달
```

아래 `ttml_qwen_language.py:161`에서 V가 만들어지고, `:163`에서 해당 언어층의 attention이 계산됩니다. 따라서 **V[0]의 차이는 해당 언어층 attention보다 앞선 경로에서 이미 나타납니다.** 언어 RoPE는 Q/K에만 적용되며, 앞선 비전 경로에도 별도의 RoPE가 있습니다.

이 사실만으로 `v_proj` 자체가 원인이라고 확정할 수는 없습니다. `v_proj`에 들어오는 영상·토큰 특징과 정규화 결과의 차이도 포함된 관측입니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''for excerpt in bundle["source_excerpts"][:2]:
    assert excerpt["matches_registered_training_source"]
    print(f"\\n{excerpt['path']}:{excerpt['first_line']}–{excerpt['last_line']}")
    print("등록된 학습 소스 SHA256 일치:", excerpt["matches_registered_training_source"])
    print(excerpt["code"])
'''))
    cells.append(nbformat.v4.new_markdown_cell(r'''## 오차를 측정한 코드와 계산식

`compare_features`는 NPU의 실제 K/V 텐서를 host로 읽고, CPU 학습 중 저장한 같은 입력의 특징과 비교합니다. NPU에서는 앞의 유효 토큰을, left padding이 있는 CPU 결과에서는 뒤의 유효 토큰을 선택합니다.

\[
\mathrm{NRMSE}(\%) = 100\,\frac{\lVert x_{NPU}-x_{CPU}\rVert_2}{\lVert x_{CPU}\rVert_2}
\]

**1.96%는 최대 원소별 상대오차나 정확도 하락률이 아닙니다.** 검사한 28개 K/V 텐서 중 가장 큰 위 정규화 L2 오차입니다. `max_abs`는 별도의 최대 원소 절대차입니다.

- **K(Key)**: attention에서 어떤 토큰 정보를 참고할지 계산할 때 쓰는 특징입니다.
- **V(Value)**: attention 가중치를 적용해 전달할 정보를 담은 특징입니다.
- 둘 다 영상·문장으로부터 계산한 **중간 특징**이며, 로봇 행동값·loss·작업 성공률이 아닙니다.
- 비교한 텐서마다 batch·KV head·token·head 차원을 모두 펼쳐 위 비율을 계산합니다. 이후 **14층 × K/V = 28개 비율 중 최대값**을 고릅니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''for excerpt in bundle["source_excerpts"][2:4]:
    print(f"\\n{excerpt['path']}:{excerpt['first_line']}–{excerpt['last_line']}")
    print(excerpt["code"])

print("\\n실제 학습 로그 원문:")
record = bundle["evidence"]["training_log"]
line = record["rows"][0]
assert hashlib.sha256(line["text"].encode()).hexdigest() == record["line_sha256"]
logged = json.loads(line["text"].removeprefix("ROTARY_FEATURE_COMPARISON "))
assert logged["corrected_max_KV_NRMSE"] == feature["corrected_max_KV_NRMSE"]
assert logged["baseline_max_KV_NRMSE"] == feature["baseline_max_KV_NRMSE"]
print(f"{record['path']}:{line['line_number']}")
print(line["text"])
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 전체 14개 언어층의 측정 결과

표의 층 번호는 사용자가 읽는 1–14이며, `layer index`는 코드의 0–13입니다. 수정 전·후는 같은 동결 가중치와 같은 첫 입력을 NPU에서 각각 실제 계산한 결과입니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''before = {(row["layer"], row["kind"]): row for row in feature["baseline"]}
after = {(row["layer"], row["kind"]): row for row in feature["corrected"]}
assert set(before) == set(after) == {(layer, kind) for layer in range(14) for kind in ["K", "V"]}
assert math.isclose(max(row["NRMSE"] for row in after.values()), feature["corrected_max_KV_NRMSE"])

print("층(index)    K 수정 전%   K 수정 후%    V 수정 전%   V 수정 후%   V 최대절대차(수정후)")
for layer in range(14):
    print(f"{layer+1:2d} ({layer:2d})    "
          f"{before[layer,'K']['NRMSE']*100:10.6f}  {after[layer,'K']['NRMSE']*100:10.6f}  "
          f"{before[layer,'V']['NRMSE']*100:10.6f}  {after[layer,'V']['NRMSE']*100:10.6f}  "
          f"{after[layer,'V']['max_abs']:.9f}")

rows = []
for layer in range(14):
    for kind in ["K", "V"]:
        rows.append({"layer_index": layer, "human_layer": layer+1, "kind": kind,
                     "before_NRMSE_percent": before[layer,kind]["NRMSE"]*100,
                     "corrected_NRMSE_percent": after[layer,kind]["NRMSE"]*100,
                     "before_max_abs": before[layer,kind]["max_abs"],
                     "corrected_max_abs": after[layer,kind]["max_abs"]})
csv_path = Path("qwen_cpu_npu_error.csv")
with csv_path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
print("\\nCSV:", csv_path.resolve())
'''))
    cpu_program = '''from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()
import hashlib, json, time
from pathlib import Path
import torch
import transformers
from transformers import Qwen2_5_VLForConditionalGeneration

torch.set_num_threads(16)
root = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
path = root / 'inputs/batch_000000001.pt'
batch = torch.load(path, weights_only=True, mmap=True)
raw = batch['raw']
valid = raw['attention_mask'][0].bool()
length = int(valid.sum())
grid = raw['image_grid_thw'][:1]
single = {'input_ids': raw['input_ids'][:1, valid],
          'attention_mask': torch.ones_like(raw['input_ids'][:1, valid]),
          'image_grid_thw': grid,
          'pixel_values': raw['pixel_values'][:int(grid.prod())]}
begin = time.monotonic()
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    '/data/s2/minseok/rdt2-assets/rdt2_vq', local_files_only=True,
    torch_dtype=torch.bfloat16, attn_implementation='sdpa')
# The original trainer also calls .to(BF16), including the RoPE buffers.
model = model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
model.model.layers = torch.nn.ModuleList(model.model.layers[:14])
model.lm_head = torch.nn.Identity()
with torch.inference_mode():
    result = model(**single, use_cache=True)
rows, fresh = [], []
for layer in range(14):
    pair = tuple(value[:, :, -length:].detach().clone()
                 for value in result.past_key_values[layer])
    fresh.append(pair)
    for j, kind in enumerate(['K', 'V']):
        value = pair[j]
        reference = batch['cpu_diagnostic_first_sample_cache'][layer][j][:, :, -length:]
        a, b = value.double(), reference.double()
        assert a.shape == b.shape and torch.isfinite(a).all()
        relative = float((a-b).norm() / b.norm())
        exact = torch.equal(value, reference)
        assert exact, (layer, kind, relative)
        rows.append({'layer': layer, 'kind': kind, 'shape': list(value.shape),
            'dtype': str(value.dtype), 'elements': value.numel(),
            'fresh_CPU_vs_original_CPU_NRMSE': relative, 'bitwise_equal': exact,
            'CPU_L2': float(a.norm()), 'CPU_RMS': float(a.square().mean().sqrt()),
            'CPU_min': float(a.min()), 'CPU_max': float(a.max()),
            'CPU_first_token_head0_first8': value[0, 0, 0, :8].float().tolist()})
out = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_kv_details_20261117')
out.mkdir(exist_ok=True)
torch.save(fresh, out / 'fresh_CPU_cache.pt')
report = {'scope': 'fresh CPU inference versus retained official CPU cache; no fresh NPU inference',
    'torch': torch.__version__, 'transformers': transformers.__version__,
    'seconds': time.monotonic()-begin, 'valid_tokens': length,
    'image_tokens': int((single['input_ids'] == model.config.image_token_id).sum()),
    'input_sha256': hashlib.file_digest(path.open('rb'), 'sha256').hexdigest(),
    'CPU_process_NPU_access_denied': True, 'fresh_NPU_executions': 0, 'rows': rows}
(out / 'CPU_reexecution.json').write_text(json.dumps(report, indent=2)+'\\n')
print('CPU_KV_DETAIL ' + json.dumps(report))
'''
    cells.append(nbformat.v4.new_markdown_cell('''## 같은 입력의 CPU 추론을 지금 다시 실행

아래 코드는 고정 환경의 별도 CPU 프로세스에서 **실제 모델을 실행**합니다. 당시 첫 증강 입력 1건을 가져와,
410개 유효 토큰과 처음 14층의 K/V를 계산한 뒤 원래 CPU 텐서와 28개 모두 직접 비교합니다.
NPU 장치 접근은 차단합니다. 진행 중인 학습과 가중치를 변경하지 않습니다.

이 검사는 **CPU 기준의 재현성**을 검증합니다. 보존되지 않은 당시 NPU 원시 텐서를 복원하거나 NPU 오차를 새로 측정하는 검사는 아닙니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''import subprocess
import sys

repo = Path('/workspace/workspace/RDT2')
python = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116/cpu_env/bin/python')
'''+"cpu_reference_code = r'''\n"+cpu_program+"'''\n"+'''
run = subprocess.run([str(python), '-c', cpu_reference_code], cwd=repo,
                     capture_output=True, text=True, check=True, timeout=120)
records = [line.removeprefix("CPU_KV_DETAIL ") for line in run.stdout.splitlines()
           if line.startswith("CPU_KV_DETAIL ")]
assert len(records) == 1
cpu_run = json.loads(records[0])
print("실제로 재실행한 코드:")
print(cpu_reference_code)
print("실행 환경:", cpu_run["torch"], "/ Transformers", cpu_run["transformers"])
print("실행 시간(초):", round(cpu_run["seconds"], 3))
print("유효 토큰:", cpu_run["valid_tokens"], "영상 토큰:", cpu_run["image_tokens"])
print("CPU 프로세스 NPU 접근 차단:", cpu_run["CPU_process_NPU_access_denied"])
print("NPU 새 실행 횟수:", cpu_run["fresh_NPU_executions"])
print("층(index)  종류  shape                 새 CPU/원래 CPU 오차%   완전 일치")
for row in cpu_run["rows"]:
    print(f"{row['layer']+1:2d} ({row['layer']:2d})  {row['kind']}    {str(row['shape']):22s}  "
          f"{row['fresh_CPU_vs_original_CPU_NRMSE']*100:.9f}           {row['bitwise_equal']}")
assert len(cpu_run["rows"]) == 28 and all(row["bitwise_equal"] for row in cpu_run["rows"])
'''))
    cells.append(nbformat.v4.new_markdown_cell(r'''## 1.964806%를 실제 텐서 크기와 값의 규모로 읽기

최대값은 **14번째 언어층 V**, 코드에서는 `cache[13][1]`입니다.
텐서 shape `[1, 4, 410, 128]`의 뜻은 **입력 1건 × KV head 4개 × 유효 토큰 410개 × head 차원 128개**입니다.
총 209,920개 값을 하나의 벡터로 펼쳐 비교한 값입니다.

같은 원소 수를 가진 텐서에서는 다음 두 비율이 같습니다.

\[
\frac{\|V_{NPU}-V_{CPU}\|_2}{\|V_{CPU}\|_2}
=\frac{\operatorname{RMSE}(V_{NPU},V_{CPU})}{\operatorname{RMS}(V_{CPU})}.
\]

아래 CPU RMS·L2·최소/최대는 **방금 실행한 실제 CPU 텐서에서 직접 계산**합니다.
반면 `추정 RMSE`와 `추정 차이 L2`는 **보존된 NRMSE × 실제 CPU RMS/L2로 역산한 값**이며,
NPU 원시 텐서에서 독립적으로 다시 계산한 수치는 아닙니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''cpu_stats = {(row["layer"], row["kind"]): row for row in cpu_run["rows"]}
worst = max(after.values(), key=lambda row: row["NRMSE"])
key = worst["layer"], worst["kind"]
stat = cpu_stats[key]
assert key == (13, "V")
implied_rmse = worst["NRMSE"] * stat["CPU_RMS"]
implied_delta_l2 = worst["NRMSE"] * stat["CPU_L2"]
print(f"최대 오차 위치: 언어층 {key[0]+1}, {key[1]} / cache[13][1]")
print("shape:", stat["shape"], "원소 수:", stat["elements"], "dtype:", stat["dtype"])
print(f"실제 CPU 값의 RMS: {stat['CPU_RMS']:.12f}")
print(f"실제 CPU 값의 L2 norm: {stat['CPU_L2']:.12f}")
print(f"실제 CPU 값의 범위: [{stat['CPU_min']}, {stat['CPU_max']}]")
print("실제 CPU 첫 토큰/head0의 앞 8값:", stat["CPU_first_token_head0_first8"])
print(f"저장된 NPU 비교 NRMSE: {worst['NRMSE']:.12f}")
print(f"저장된 NPU 비교 최대 원소 절대차: {worst['max_abs']:.9f}")
print(f"통계에서 역산한 차이 L2: {implied_delta_l2:.12f}")
print(f"통계에서 역산한 RMSE: {implied_rmse:.12f}")
print(f"NRMSE(%) = {implied_rmse:.12f} / {stat['CPU_RMS']:.12f} × 100 = {worst['NRMSE']*100:.9f}%")
print("마지막 줄은 저장된 비율의 의미를 풀어쓴 것이며 NPU 오차의 새 측정이 아닙니다.")
print("\\n선택한 네 텐서의 규모와 오차:")
print("층   종류   CPU RMS      NPU 비교 NRMSE%    최대 원소 절대차")
for layer in [0, 13]:
    for kind in ["K", "V"]:
        c, n = cpu_stats[layer,kind], after[layer,kind]
        print(f"{layer+1:2d}    {kind}    {c['CPU_RMS']:11.7f}     {n['NRMSE']*100:11.7f}       {n['max_abs']:.9f}")
print("K와 V의 값 규모가 달라 최대 절대차와 상대 L2 오차의 순위가 다를 수 있습니다.")
'''))
    cells.append(nbformat.v4.new_code_cell('''fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout="constrained")
for ax, kind in zip(axes, ["K", "V"]):
    layers = list(range(1, 15))
    a = [before[layer,kind]["NRMSE"]*100 for layer in range(14)]
    b = [after[layer,kind]["NRMSE"]*100 for layer in range(14)]
    ax.plot(layers, a, "o--", color="#b8633d", linewidth=1.8, markersize=4, label="Before RoPE correction")
    ax.plot(layers, b, "o-", color="#2764a5", linewidth=2, markersize=4, label="After RoPE correction")
    ax.axhline(0, color="#8b949e", linewidth=0.8)
    ax.set(title=f"{kind} cache vs official CPU", xlabel="Language layer (1-based)")
    ax.set_xticks(layers); ax.set_ylim(-0.06, 2.6)
    ax.grid(alpha=0.2); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    if kind == "V":
        ax.annotate(f"Layer 1: {b[0]:.4f}%", (1, b[0]), xytext=(2.2, 0.35),
                    arrowprops={"arrowstyle":"->", "color":"#2764a5"}, color="#174675")
        ax.annotate(f"Layer 14: {b[-1]:.4f}%", (14, b[-1]), xytext=(7.4, 2.35),
                    arrowprops={"arrowstyle":"->", "color":"#2764a5"}, color="#174675")
axes[0].set_ylabel("Normalized L2 error (%)")
fig.suptitle("Measured first augmented input; 14 selected language KV layers", fontsize=13)
fig.savefig("qwen_cpu_npu_error.png", dpi=180)
fig.savefig("qwen_cpu_npu_error.svg")
plt.close(fig)
display(Image(filename="qwen_cpu_npu_error.png"))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 수정된 위치 인코딩과 남은 특징 오차를 구분

아래 검사는 공식 CPU Transformers 4.51.3의 실제 RoPE 모듈을 BF16으로 이동한 결과와, NPU 포팅의 host 메타데이터를 비교한 별도 검사입니다. 실제 입력 3건의 위치·window·sin/cos가 bitwise 일치합니다. **이 결과가 학습된 시각·언어 특징 전체의 일치를 뜻하지는 않습니다.**
'''))
    cells.append(nbformat.v4.new_code_cell('''print("공식 BF16 RoPE 메타데이터 비교:", "PASS" if rotary["passed"] else "FAIL")
for row in rotary["cases"]:
    print("sample", row["sample"], "수정 후 검사:", row["corrected_bitwise_equal"])
    print("  수정 전 cos 최대절대차:",
          "text =", row["legacy_text_cos_max_abs"],
          "vision =", row["legacy_vision_cos_max_abs"])
assert rotary["passed"] and all(all(row["corrected_bitwise_equal"].values()) for row in rotary["cases"])
print("\\n전체 특징에서 관측된 최대 NRMSE:")
print(f"  수정 전 {feature['baseline_max_KV_NRMSE']*100:.6f}%")
print(f"  수정 후 {feature['corrected_max_KV_NRMSE']*100:.6f}%")
print("  차이가 0인가?", feature["corrected_max_KV_NRMSE"] == 0)
print("  전체 수치 동등성이 확립됐는가?", feature["full_numerical_equivalence_established"])
print("\\n실제 수정 코드:")
print(bundle["source_excerpts"][4]["code"])
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 이 출력으로 확정할 수 있는 범위

| 지점 | 현재 증거 | 결론 |
|---|---|---|
| RoPE 위치·sin/cos | 실제 3입력의 공식 CPU 메타데이터와 bitwise 일치 | 확인한 메타데이터 조건은 수정됨 |
| `vision.forward` 출력 | 이번 기록에 별도 비교 텐서/통계 없음 | 최초 원인 위치 미확정 |
| 결합 임베딩·첫 입력 정규화·`v_proj`의 같은-입력 단독 연산 | 이번 기록에 분리 측정 없음 | 어느 연산이 주원인인지 미확정 |
| 언어 `cache[0]` | K 0.043456%, V 0.743709% | 첫 언어층 attention 전에 이미 차이가 있음 |
| 언어 `cache[13]` | V 1.964806% | 14번째 층 V까지 남은 차이를 확인 |
| 이후 행동 결과·수렴·로봇 성공 | 이 특징 비교만으로 평가하지 않음 | 이 노트북으로 판정 불가 |

다음 원인 분리 검사는 같은 실제 입력에서 비전 출력 → 결합 임베딩 → 첫 정규화 → V 투영의 출력을 각각 저장하고, 각 NPU 연산의 **동일 입력**을 CPU 연산에도 주어 비교하는 방식입니다. 여기에는 그 검사를 실행한 것처럼 만든 출력이 없습니다.

**현재 원시 NPU 텐서가 없어 재계산할 수 없는 항목**: 원소별 CPU/NPU 값 쌍, 가장 큰 차이가 난 token/head/차원 좌표, 원소 오차 분포, PCC 및 다른 입력에 대한 일반화 오차입니다. 저장된 최대 절대차 0.37109375의 좌표도 남아 있지 않습니다.
'''))
    notebook=nbformat.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},
        'evidence_scope':'fresh CPU model replay and saved NPU measurement statistics; no fresh NPU execution',
        'captured_utc':bundle['captured_utc']})
    nbformat.validate(notebook)
    NotebookClient(notebook,timeout=120,kernel_name='python3',
        resources={'metadata':{'path':str(output.parent)}}).execute()
    code_cells=[cell for cell in notebook.cells if cell.cell_type=='code']
    assert all(cell.execution_count is not None and not any(row.output_type=='error' for row in cell.outputs)
        for cell in code_cells)
    assert not any('\x0c' in cell.source or '\r' in cell.source for cell in notebook.cells)
    assert any(row.output_type=='display_data' and 'image/png' in row.data
        for cell in code_cells for row in cell.outputs)
    nbformat.write(notebook,output)
    rendered,_=HTMLExporter().from_notebook_node(notebook)
    output.with_suffix('.html').write_text(rendered)
    numeric=repo/'notebooks/qwen_cpu_npu_error_numeric_details.json'
    numeric.write_text(json.dumps({'CPU_reexecution':json.loads(Path('/data/s2/minseok/rdt2-assets/evidence/qwen_kv_details_20261117/CPU_reexecution.json').read_text()),
        'NPU_statistics':evidence['native_rotary_feature_comparison.json'],
        'fresh_NPU_executions':0,'NPU_raw_tensors_retained':False},indent=2)+'\n')
    (output.parent/'qwen_cpu_npu_error_evidence.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n')
    print(output)
    print('Executed code cells:',len(code_cells),'errors:0; embedded chart:yes')
    for cell in code_cells:
        for row in cell.outputs:
            if row.output_type=='stream' and ('층(index)' in row.text or '차이가 0인가?' in row.text):print(row.text)


if __name__=='__main__':main()
