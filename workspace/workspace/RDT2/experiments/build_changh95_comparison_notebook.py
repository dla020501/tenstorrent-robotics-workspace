"""Executed comparison report: author code/claims and fresh CPU observations."""
import hashlib
import json
from pathlib import Path

import nbformat
import numpy as np
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    repo=Path('/workspace/workspace/RDT2')
    root=Path('/data/s2/minseok/rdt2-assets/reference/changh95/comparison_20261117')
    cpu=json.loads((root/'cpu_validation/CPU_vs_published_NPU.json').read_text())
    assert cpu['completed'] and cpu['fresh_CPU_observations']==24 and cpu['fresh_NPU_executions']==0
    registration=json.loads((root/'comparison_registration.json').read_text())
    npu=json.loads((root/'published_NPU_variant_comparison.json').read_text())
    excerpts=[]
    for model,name,start,end in [
        ('pi05-base-bh-galaxy','eval/pi05_policy_server.py',612,667),
        ('pi05-base-bh-galaxy','code/models/experimental/pi0_5/common/configs.py',15,61),
        ('qwen3-32b-bh-galaxy','metal/models/demos/llama3_70b_galaxy/tests/test_qwen_accuracy.py',443,460),
        ('qwen3-32b-bh-galaxy','metal/models/demos/llama3_70b_galaxy/tt/llama_mlp.py',140,182),
        ('pi05-base-p150','code/models/experimental/pi0_5/tests/pcc/golden_openpi.py',4,15),
    ]:
        path=root/model/name;raw=path.read_bytes();lines=raw.decode().splitlines()
        excerpts.append({'model':model,'file':name,'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),
            'code':'\n'.join(f'{i+1:4d} {lines[i]}' for i in range(start-1,min(end,len(lines))))})
    bundle={'registration':registration,'fresh_CPU_vs_published_NPU':cpu,'published_NPU_variants':npu,
        'source_excerpts':excerpts,'input_preflight':json.loads((root/'cpu_validation/input_contract_preflight.json').read_text()),
        'RDT2_features':json.loads(Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116/native_rotary_feature_comparison.json').read_text())}
    with np.load(root/'cpu_validation/CPU_outputs.npz',allow_pickle=False) as values:
        vectors={'fresh_CPU':values['norm'][0,:,:7].tolist()}
    for name,path in [('single_chip_v1','data/raw_tt.npz'),('TP8_v1','data/refs/tp-latency/raw_tp8.npz'),
        ('TP8_MC','data/refs/tp-latency/raw_mc_c2_l32_s32_h10_n10_libero.npz')]:
        with np.load(root/'pi05-base-bh-galaxy'/path,allow_pickle=False) as values:vectors[name]=values['norm'][0,:,:7].tolist()
    bundle['first_observation_normalized7_vectors']=vectors
    cells=[nbformat.v4.new_markdown_cell('''# changh95 Qwen3·π0.5 포팅과 현재 RDT2 비교

**여기서 직접 실행한 것은 저자가 배포한 π0.5 FP32 CPU 기준 코드의 24개 관측입니다. 비교 대상 NPU 값은 저자가 공개한 실제 출력 파일입니다. 새 로컬 NPU 실행은 0회입니다.**

CPU 모델 실행은 `experiments/compare_changh95_pi05_cpu.py`에서 수행했습니다. 이 노트북은 그 실행 결과를 내장해 표·그래프·실제 출력 값을 다시 보여줍니다. Run All은 모델 추론을 다시 실행하지 않습니다.

별도 32칩 Galaxy가 없다는 사용자 답변에 따라 기존 RDT2 학습을 보존했습니다. Qwen3 전체 모델의 새 CPU↔NPU 비교나 LIBERO 재평가는 실행하지 않았습니다.

| 항목 | 현재 RDT2 | changh95 Qwen3-32B | changh95 π0.5 |
|---|---|---|---|
| backbone | Qwen2.5-VL: 시각·언어, 언어 28층 중14개KV 사용 | Qwen3: 텍스트 전용 64층 | SigLIP 27층 + PaliGemma/Gemma 18층 |
| 언어 hidden / KV heads / head dim | 3584 / 4 / 128 | 5120 / 8 / 128 | 2048 / 1 / 256 |
| 역할 | 로봇 조건 특징 + FM 학습·추론 | LLM 추론·서빙 | 이미 LIBERO 학습된 모델의 추론·서빙 |
| NPU 구현 | TTML autograd + 직접 작성한 SFPU/resident 연산 | TTNN matmul·SDPA·CCL·trace·융합 커널,32칩8×4 | TTNN/전문 megakernel, 단일 칩 또는TP8·fleet |
| 정밀도 | BF16 파라미터 + FP32 누적/optimizer | BFP8 MLP·KV를 포함한 혼합 정밀도 | BF16/BFP8 혼합, FP32 기준과 대조 |

**교체 가능한 동일 모델이 아닙니다.** Qwen3는 시각 encoder가 없고 KV 형상·가중치·QK norm 구조가 다릅니다. π0.5는 별도의 시각·언어 backbone과 action expert, 전처리·가중치를 사용합니다. 개별 커널·검증 방식을 참고할 수 있지만 모델 코드를 그대로 RDT2 backbone에 넣을 수는 없습니다.
''')]
    cells.append(nbformat.v4.new_code_cell('''import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
'''+ '\nbundle = json.loads('+repr(json.dumps(bundle,ensure_ascii=False))+')\n'+'''
cpu = bundle["fresh_CPU_vs_published_NPU"]
print("CPU 검증 완료 UTC:", cpu["completed_utc"])
print("새 CPU 관측:", cpu["fresh_CPU_observations"], "/ 새 로컬 NPU 실행:", cpu["fresh_NPU_executions"])
print("CPU 장치 접근 차단:", cpu["CPU_process_NPU_access_denied"])
print("TTNN import 차단:", cpu["TTNN_import_blocked"])
print("저자 CPU 소스 변경:", not cpu["author_source_hashes_unchanged"])
print("같은 checkpoint SHA256:", cpu["pinned_checkpoint"]["sha256"])
print("24개 관측 해시 일치:", cpu["all_reference_observation_hashes_matched"])
print("seed·episode·토큰 수 일치:", cpu["all_reference_noise_seeds_episode_keys_and_token_counts_matched"])
print("실행한 CPU backend:", cpu["CPU_backend"]["impl"])
print("CPU Torch 버전:", cpu["CPU_backend"]["torch"])
print("모델 가중치 revision:", cpu["pinned_checkpoint"]["revision"])
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 저자 보고값과 직접 재측정값의 구분

- **Qwen3 카드 보고값:** CI token matching top-1 96.4%, top-5 100%. 코드상 같은 reference token을 차례로 입력하며 저장된 Hugging Face reference의 top-1/top-5와 NPU argmax를 비교합니다. 모든 CPU tensor가 같다는 검사가 아닙니다. Reference 생성 코드는 CUDA가 있으면 CUDA, 아니면 CPU를 선택하므로 이 카드 수치를 순수 CPU 실측으로 단정하지 않습니다.
- **π0.5 카드 보고값:** 단일 칩 기준 OpenPI **GPU** FP32 golden 대비 PCC 평균0.99986·최소0.99961. 현 MC 모드의 LIBERO 성공은 TP8 1936/2000, per-chip fleet 1949/2000으로 보고됩니다. 여기서 새로 재평가한 성공률이 아닙니다.
- “bit-identical”은 해당 NPU 경로의 반복·칩·같은 MC 방식의 서빙 결과와 그 기준 출력 사이의 일치입니다. **CPU↔NPU 전체 수치 일치라는 뜻이 아닙니다.**
- π0.5 성공률은 `pi05_base` 무학습 모델이 아닌 **`lerobot/pi05_libero` fine-tune**의 추론입니다. NPU로 fine-tune했다는 결과가 아닙니다. 현재 RDT2 공식 예제의 무작위 FM 초기화 학습과 구분합니다.

출처: [Qwen3 고정 revision](https://huggingface.co/changh95/qwen3-32b-bh-galaxy/blob/82d5c969d0e66b072c2a0925566278c9070f73be/README.md), [π0.5 고정 revision](https://huggingface.co/changh95/pi05-base-bh-galaxy/blob/92e1864fc0f369124a29017c972f3bf053fc1d63/README.md), [π0.5 측정 보고서](https://huggingface.co/changh95/pi05-base-bh-galaxy/blob/92e1864fc0f369124a29017c972f3bf053fc1d63/RESULTS.md).
'''))
    cells.append(nbformat.v4.new_code_cell('''print("저자 보고 / 이 노트북의 새 로컬 모델 측정값 아님")
print(json.dumps(bundle["registration"]["author_reported"], ensure_ascii=False, indent=2))
'''))
    cells.append(nbformat.v4.new_markdown_cell(r'''## 직접 실행한 CPU와 공개 NPU 출력의 차이

공식 checkpoint `a217bfd3...`의 SHA256, tokenizer·normalizer SHA256, 관측 hash, noise seed, episode key 및 token 수를 확인했습니다. **저자 배포 CPU backend를 수정 없이 사용**했고, 이미지 정규화·토큰화·잡음·후처리도 배포 processor를 그대로 사용했습니다.

주 지표는 **정규화된 실제 LIBERO action 7차원 × horizon10**의 관측별 비교입니다. 32차원 전체 및 물리 action으로 역정규화한 오차는 JSON에 별도 포함합니다.

\[
\mathrm{NRMSE} = \frac{\lVert a_{NPU}-a_{CPU}\rVert_2}{\lVert a_{CPU}\rVert_2}
\]

**PCC와 NRMSE는 서로 다른 지표입니다.** `1-PCC`를 퍼센트 수치오차로 읽으면 안 됩니다. RDT2의 1.96%는 한 입력의 중간 특징 오차이므로, 여기의 최종 action 오차와 직접 우열을 매길 수도 없습니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''print("NPU 공개 출력 경로     평균 PCC7     최소 PCC7    평균 NRMSE7(%)  최대 NRMSE7(%)  정확한값 일치 관측")
for name, row in cpu["summary"].items():
    print(f"{name:20s} {row['PCC7_mean']:.8f}  {row['PCC7_min']:.8f}  "
          f"{row['NRMSE7_mean']*100:14.6f}  {row['NRMSE7_max']*100:14.6f}  "
          f"{row['bitwise_equal_rows']}/{row['rows']}")
print("\\n각 관측별 결과:")
for row in cpu["results"]:
    print("row", row["row"], row["episode_key"], "seed", row["noise_seed"],
          {name: {"PCC7":round(m["normalized7"]["PCC"],8), "NRMSE7_percent":round(m["normalized7"]["NRMSE"]*100,6)}
           for name,m in row["comparisons"].items()})
'''))
    cells.append(nbformat.v4.new_code_cell('''fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
colors = ["#2764a5", "#c46d3b", "#368675"]
for color, name in zip(colors, cpu["summary"]):
    values = [row["comparisons"][name]["normalized7"] for row in cpu["results"]]
    axes[0].plot(range(24), [v["PCC"] for v in values], "o-", ms=3, lw=1.4, color=color, label=name)
    axes[1].plot(range(24), [v["NRMSE"]*100 for v in values], "o-", ms=3, lw=1.4, color=color, label=name)
axes[0].axhline(1, ls="--", color="gray", lw=0.8)
axes[0].set(title="PCC: saved NPU vs fresh CPU", ylabel="Pearson correlation")
axes[1].set(title="Normalized L2: saved NPU vs fresh CPU", ylabel="NRMSE of 7 action dims (%)")
for ax in axes:
    ax.set_xlabel("Published observation row (0-based)")
    ax.grid(alpha=.2); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
fig.suptitle("pi05_libero: same 24 observations, checkpoint, noise and preprocessing")
fig.savefig("changh95_pi05_cpu_comparison.png", dpi=180)
fig.savefig("changh95_pi05_cpu_comparison.svg")
plt.close(fig)
display(Image(filename="changh95_pi05_cpu_comparison.png"))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 첫 관측의 실제 출력 값

정규화된 action 7차원 중 첫3개 시간 행입니다. CPU 값은 이번 실행에서 생성했고, NPU 값은 공개 NPZ의 원래 값입니다. 아래에는 반올림해 출력하지만 앞의 오차 지표는 원래 정밀도 배열로 계산했습니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''vectors = bundle["first_observation_normalized7_vectors"]
for name, values in vectors.items():
    print("\\n", name)
    for row in values[:3]: print(" ".join(f"{value: .8f}" for value in row))
print("\\nTP8_MC - fresh_CPU (첫3개 시간 행):")
for actual, reference in zip(vectors["TP8_MC"][:3], vectors["fresh_CPU"][:3]):
    print(" ".join(f"{a-b: .8f}" for a,b in zip(actual,reference)))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 참고: 공개된 NPU 방식 사이에도 차이가 있음

아래는 **NPU↔NPU** 재계산이며 CPU 검사가 아닙니다. 같은 공개 관측과 seed의 단일 칩 v1 출력에 대해 TP8 v1, TP8 MC 출력이 얼마나 다른지 확인했습니다. CPU와 bit-identical하다는 주장과 NPU 자체 경로 간 재현성을 혼동하지 않기 위한 보조 비교입니다.
'''))
    cells.append(nbformat.v4.new_code_cell('''print(json.dumps(bundle["published_NPU_variants"], ensure_ascii=False, indent=2))
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 실제 코드 발췌

순서: π0.5 FP32 CPU backend / Gemma 설정 / Qwen3 token match 판정 / Qwen3 MLP BFP8 변환 / OpenPI golden의 실제 출처(GPU).
'''))
    cells.append(nbformat.v4.new_code_cell('''for item in bundle["source_excerpts"]:
    print("\\n", item["model"], item["file"])
    print("SHA256", item["sha256"])
    print(item["code"])
'''))
    cells.append(nbformat.v4.new_markdown_cell('''## 결과의 한계

확인한 것은 저자 코드·고정 가중치의 **새 CPU 실행과 공개 NPU 출력의 수치 비교**입니다. 저자의 NPU 실행 환경을 새로 독립 재현한 검사는 아닙니다. Qwen3의 32칩 full-model 오차는 새로 측정하지 않았으며 공개 token-match 결과와 코드만 확인했습니다. 새로운 LIBERO rollout·학습도 실행하지 않았습니다.

현재 RDT2와의 차이는 모델 자체, 준비된 가중치의 학습 상태, 정밀도·연산 순서·샤딩, 검증 지표 및 테스트셋입니다. 같은 architecture의 동일 입력에서 개별 연산을 대조해야 RDT2의 잔여 특징 오차 원인을 특정할 수 있습니다.

CPU 기준은 이 호스트의 Torch2.14.1+cpu이며, 공개 NPU 출력은 저자의 TT-Metal668c/Torch2.11 배포 환경에서 생성됐습니다. 모든 소프트웨어 버전까지 맞춘 새 양쪽 하드웨어 실험은 아니므로, 관측한 차이를 특정 커널 하나의 원인으로 단정하지 않습니다.
'''))
    notebook=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'measurement_scope':cpu['scope']})
    output=repo/'notebooks/changh95_port_comparison.ipynb'
    NotebookClient(notebook,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(output.parent)}}).execute()
    nbformat.validate(notebook)
    assert not any(row.output_type=='error' for cell in notebook.cells if cell.cell_type=='code' for row in cell.outputs)
    nbformat.write(notebook,output);rendered,_=HTMLExporter().from_notebook_node(notebook)
    output.with_suffix('.html').write_text(rendered)
    (output.parent/'changh95_port_comparison_evidence.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n')
    print(output);print(json.dumps(cpu['summary'],indent=2))


if __name__=='__main__':main()
