"""Render measured GR00T CPU comparisons and RDT2 operator-isolation results."""
import hashlib
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    repo = Path('/workspace/workspace/RDT2')
    groot = Path('/data/s2/minseok/rdt2-assets/reference/changh95/groot_comparison_20261117')
    qwen = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_groot_repair_20261117')
    files = {'GR00T_CPU':groot/'CPU/report.json','GR00T_dataset_CPU':groot/'dataset_CPU/report.json',
             'RDT2_CPU':qwen/'CPU_trace_summary.json',
             'RDT2_CPU_flash_probe':qwen/'CPU_flash_contract_probe.json',
             'RDT2_load_only_ablation':qwen/'load_only_rotary_buffers_FP32/CPU_trace_summary.json'}
    bundle = {key:json.loads(path.read_text()) for key,path in files.items()}
    bundle['provenance'] = {key:{'path':str(path),'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()}
                            for key,path in files.items()}
    cells = [nbformat.v4.new_markdown_cell('''# GR00T N1.5 p150 비교와 RDT2 Qwen 원인 분리

실제 실행한 것은 **GR00T CPU 추론(고정 데모 1입력 + 5개 에피소드의 50개 관측)**과
**RDT2의 동일 증강 입력에 대한 CPU 비교 실험**입니다.
이 노트북은 저장된 실행 결과를 재출력합니다. **새 NPU 실행·로봇 rollout·학습 수정 검증은 아직 없습니다.**

중요한 정정: 이 GR00T N1.5 체크포인트는 **Qwen3-1.7B** 기반이며 Qwen2.5-VL이 아닙니다.
[NVIDIA 공식 N1.5 설정](https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/n1.5-release/gr00t/model/backbone/eagle2_hg_model/config.json),
[참고한 p150 포트](https://huggingface.co/changh95/GR00T-N1.5-3B-p150).
실제 체크포인트의 Q/K 정규화 가중치도 확인했습니다.

| 항목 | GR00T N1.5 포트 | 현재 RDT2 |
|---|---|---|
| 언어 모델 | Qwen3-1.7B 앞 12층 | Qwen2.5-VL-7B, 행동 조건에 앞 14층 사용 |
| 숨김 차원 / Q·KV head | 2048 / 16·8 | 3584 / 28·4 |
| Q/K 정규화 | 있음 | 없음 |
| 위치 인코딩 | 1차원 RoPE | 영상 및 다중 모달 위치 인코딩 |
| 직접 재사용 판단 | 정밀도 설정·진단 방법 참고 | Q/K 정규화를 임의 추가하면 원래 모델 함수가 바뀜 |
''')]
    cells.append(nbformat.v4.new_code_cell('''import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, Image
'''+'bundle = json.loads('+repr(json.dumps(bundle,ensure_ascii=False))+')\n'+'''
for name, item in bundle["provenance"].items():
    print(name, item["path"])
    print(" SHA256:", item["sha256"])
print("노트북 자체의 새 모델/NPU 실행 횟수: 0")
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## GR00T: 같은 체크포인트·영상·관절 상태·고정 노이즈

포트 소스를 수정하지 않고 FP32 CPU 구현을 실행했습니다. 3개 가중치 파일 총 5.45GB의 SHA256이
공식 체크포인트와 일치합니다. 비교 대상은 함께 공개된 **공식 CPU FP32 출력** 및 **공식 GPU BF16 출력**입니다.
GPU BF16 결과를 NPU 측정값으로 해석하면 안 됩니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''r = bundle["GR00T_CPU"]
print("체크포인트:", r["checkpoint"]["repo"], r["checkpoint"]["revision"])
print("포트 revision:", r["port_revision"])
for key in ["CPU_vs_official_FP32_CPU", "CPU_vs_published_official_BF16_GPU"]:
    row = r[key]
    print(key)
    print(f"  PCC {row['PCC']:.12f}, 상대 L2 오차 {row['NRMSE']*100:.8f}%, 최대 절대차 {row['max_abs']:.9g} rad")
print("새 NPU 실행:", r["fresh_NPU_executions"], "새 rollout:", r["robot_rollouts_executed"])
print("아래 NPU 통계는 제작자가 공개한 값이며 원시 NPU 출력의 재계산 값이 아닙니다:")
for key, row in r["author_published_NPU_statistics_only"]["per_group"].items():
    print(key, "PCC", row["pcc"], "max_abs", row["max_abs"])
print("\\n공식 GR1 데이터 5에피소드 × 고르게 뽑은 10관측의 CPU 추론:")
d = bundle["GR00T_dataset_CPU"]
print("샘플", d["samples"], "CPU 추론 시간(초)",d["CPU_seconds"])
print("기록된 다음 16단계 팔 행동 대비 CPU MSE(rad²):",d["CPU_arm_MSE_vs_recorded_next16"])
print("현재 관절 위치 유지 기준의 MSE(rad²):",d["hold_arm_MSE_vs_recorded_next16"])
print("이 결과는 기록 데이터의 오프라인 오차이며, 시뮬 성공률이나 새 NPU 비교가 아닙니다.")
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## RDT2: CPU 기준 재현과 원인 분리

진행 중인 공식 학습이 저장한 첫 실제 증강 입력을 다시 사용했습니다. 동일한 Torch 2.7.1 / Transformers 4.51.3입니다.
모델 로드 뒤 `.to(dtype=torch.bfloat16)`까지 일치시키면 **CPU K/V 28개가 기존 공식 CPU 출력과 완전히 일치**합니다.
left padding을 제거해도 이 입력의 결과는 동일합니다.

반면 CPU만 사용해도 attention을 기본 구현에서 Math 구현으로 바꾸면 최대 K/V 상대 L2 오차가 **1.442%**입니다.
따라서 CPU/NPU attention의 중간 정밀도·반올림 위치 차이를 분리해서 확인해야 합니다.
이 CPU 비교만으로 기존 NPU 오차 전체를 설명하거나 NPU 커널 오류가 없다고 결론낼 수는 없습니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''r = bundle["RDT2_CPU"]
print("Torch", r["torch"], "Transformers", r["transformers"])
print("유효 길이", r["valid_length"], "원본 길이", r["padded_length"])
print("RoPE 버퍼:", r["rotary_buffers"])
for key, row in r["cases"].items():
    print(key, "최대 K/V 상대 L2 오차(%)", row["max_KV_NRMSE"]*100)
assert r["cases"]["padded_default"]["max_KV_NRMSE"] == 0
assert r["cases"]["trimmed_default"]["max_KV_NRMSE"] == 0
fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
for key,label in [("trimmed_default","CPU original, reproduced"),("trimmed_math","CPU Math attention")]:
    rows = [row for row in r["cases"][key]["vs_official_CPU"] if row["kind"] == "V"]
    ax.plot([row["layer"]+1 for row in rows],[row["NRMSE"]*100 for row in rows],"o-",label=label)
probe = bundle["RDT2_CPU_flash_probe"]
rows = [row for row in probe["propagated_cache"] if row["kind"] == "V"]
ax.plot([row["layer"]+1 for row in rows],[row["NRMSE"]*100 for row in rows],"o--",label="CPU Flash formula probe")
ax.set(xlabel="Language layer",ylabel="V cache relative L2 error (%)",title="CPU-only interventions on the same official input")
ax.legend(frameon=False);ax.grid(alpha=.2)
fig.savefig("groot_rdt2_cpu_isolation.png",dpi=160)
plt.close(fig)
display(Image(filename="groot_rdt2_cpu_isolation.png"))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 조심해야 할 두 가지 결론

1. **정밀도 계약을 맞춰야 함**: 로드만 하고 RoPE 버퍼를 FP32로 둔 별도 CPU 비교에서는 최대 K/V 오차 2.348%가 생겼습니다.
   이것은 기존 NPU의 BF16 RoPE 수정이 왜 필요했는지 보여주는 대조 실험이며, 새로 고친 NPU 오류라는 주장이 아닙니다.
2. **한 연산의 높은 일치율이 전체 특징의 일치를 보장하지 않음**: CPU Flash 방식의 BF16 exponential 반올림을 흉내 낸
   같은 입력 attention 연산의 최대 상대 L2 오차는 0.005%보다 작지만, 14층 전파 뒤 V 오차는 1.348% 남았습니다.
   이 후보를 수정 완료로 채택하지 않았습니다.

진행 중인 PCI5 학습과 그 소스는 변경하지 않았습니다. 별도 유휴 PCI6 사용 여부를 확인 중이며,
허용되면 새 NPU에서 비전 출력 → 결합 임베딩 → 첫 정규화 → Q/K/V 투영을 저장하고,
각 NPU 연산의 동일 입력을 CPU에도 주어 원인을 분리합니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''r = bundle["RDT2_CPU_flash_probe"]
print("CPU Flash 공식 근사, 같은 입력 attention 최대 상대 L2 오차(%):",
      max(row["same_input_NRMSE"] for row in r["same_input_attention"])*100)
print("CPU Flash 공식 근사, 14층 전파 뒤 최대 K/V 오차(%):",r["max_KV_NRMSE"]*100)
print("NPU 수정 검증 완료: False")
print("소스:", r["source"])
'''))
    notebook = nbformat.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
        'language_info':{'name':'python'},'scope':'saved fresh CPU measurements; no new NPU execution'})
    out = repo/'notebooks/groot_rdt2_qwen_comparison.ipynb'
    NotebookClient(notebook,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(out.parent)}}).execute()
    assert not any(o.output_type=='error' for c in notebook.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.write(notebook,out)
    body,_ = HTMLExporter().from_notebook_node(notebook)
    out.with_suffix('.html').write_text(body)
    (out.parent/'groot_rdt2_qwen_evidence.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n')
    print(out)
    print('Executed code cells:',sum(c.cell_type=='code' for c in notebook.cells),'errors: 0')


if __name__ == '__main__':
    main()
