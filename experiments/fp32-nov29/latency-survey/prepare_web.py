"""Produce the public table from the measured outputs, converting the native API microseconds to milliseconds."""
from pathlib import Path
import csv
import json
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

D=Path(__file__).resolve().parent
A=Path('/workspace/workspace/outputs/vla-web/dist/brief')
E=A/'evidence'
def read(p):return json.loads((D/p).read_text())
n=read('native/results.json')['results']
att=read('attention/measurements.json')['rows']
pol=read('policy/policy-latency.json')['rows']
vis=read('vision/results.json')['cases']
update=read('update/results.json')['cases']
V={r['case']:r for r in vis}
rows=[]
def match(name,group,setting,n,threads,cpu,res,host,notes):
    def pair(x):
        return [x['p50_ms'],x['p95_ms']] if x else ['','']
    rows.append([group,name,setting,n,threads,*pair(cpu),*pair(res),*pair(host),notes])
def pp(src,prefix):return {p:src[prefix+p] for p in ['p50_ms','p95_ms']}
def us(r):return {f'p{q}_ms':r[f'p{q}_us']/1000 for q in (50,95)}
for r in pol:
    if r['mode']=='vector' and r['batch']==1:
        match('MAPush 상위 정책','대표','실제 PhysX 관측 1개 · FP32',160,1,pp(r,'cpu_'),None,pp(r,'tt_'),'같은 쌍별 합산식. NPU 행동 320개 모두 기존 rollout 기록과 일치.')
match('ACT 행동 출력층 학습','대표','시연 100스텝 · FP32 SGD 1회',60,1,update['cpu_matched_vector'],update['xla_resident_vector'],update['xla_host_roundtrip_vector'],'같은 FP32 연산식으로 손실·기울기·새 가중치가 CPU와 비트 단위 일치. 왕복에는 가중치 입력과 결과 텐서 5개 회수 포함.')
for seq in (64,2048):
    r=next(r for r in att if r['sequence']==seq)['modes']
    match('융합 SDPA','대표',f'BF16 · 길이 {seq:,} · 헤드 8개',64,4,r['cpu_bf16'],r['tt_resident'],r['tt_host_roundtrip'],f'CPU도 최적화된 SDPA. 독립 FP32 기준에 대한 NPU 출력 MAE {r["tt_resident"]["correctness"]["mae"]:.5f}.')
for k,label,hint in [('openvla_action','OpenVLA 행동 어휘 투영','256개 행동 어휘'),('openvla_vocab','OpenVLA 전체 어휘 투영','32,064개 어휘')]:
    a=n[k];m=a['paths']
    match(label,'대표',f'실제 은닉 상태 7개 · 너비 4,096 · {hint}',75,4,us(m['cpu4']),us(m['resident']),us(m['host']),f'가중치 상주. CPU와 최댓값 토큰 7/7 일치, 로짓 MAE {a["error_against_timed_cpu"]["mae"]:.6f}.')
match('DreamVLA 방식 영상 이동','대표','TTNN 0.82 · RGB 32×32, 직접 호출',200,1,V['cpu_forward_native_runtime'],V['ttnn_resident_forward'],V['ttnn_host_roundtrip_forward'],'상주는 32채널로 패딩한 입력. 왕복은 영상·좌표를 보내고 원래 RGB로 복원. 출력 MAE 0.001480.')
for k,label,note in [('cdf','4개 확률의 누적합','CPU와 4개 전부 일치.'),('pow','제곱의 역전파','0과 음수가 있는 기울기 1,024개 모두 CPU와 일치.'),('prod','곱의 역전파','행마다 0 한 개. 1,024개가 CPU와 일치.'),('gelu','Accurate GELU 역전파','BF16 변형. 아래 미구현 FastLut 역전파와 별개.')]:
    a=n[k];m=a['paths']
    match(label,'추가',('BF16' if k=='gelu' else 'FP32')+' · TTNN 0.82.0',75,4,us(m['cpu4']),us(m['resident']),us(m['host']),note)
for k in ('mm32','mm256','mm1024','mm2048'):
    a=n[k];m=a['paths']
    match('정방 행렬곱','추가',f'{int(k[2:]):,}×{int(k[2:]):,} · FP32 텐서',75,4,us(m['cpu4']),us(m['resident']),us(m['host']),f'고정 가중치 상주. FP32 CPU 기준 MAE {a["error_against_timed_cpu"]["mae"]:.6f}.')
for seq in (256,1024):
    r=next(r for r in att if r['sequence']==seq)['modes']
    match('융합 SDPA','추가',f'BF16 · 길이 {seq:,}',64,4,r['cpu_bf16'],r['tt_resident'],r['tt_host_roundtrip'],'인과적 어텐션. dropout 0, 헤드 8개, 헤드 폭 64.')
for stage,label in [('forward','순전파'),('forward_backward','순전파+역전파')]:
    match('영상 이동 · CPU 대체','추가','TT-XLA · '+label,200,1,V['cpu_'+stage],V['xla_resident_'+stage],V['xla_host_roundtrip_'+stage],'실행 카운터에서 샘플링의 CPU 대체를 매회 확인. 상주 열도 CPU 대체를 포함한 TT-XLA 호출시간.')
for r in pol:
    if r['mode']=='vector' and r['batch']==4 or r['mode']=='dot_primitive':
        setting='쌍별 FP32 합산' if r['mode']=='vector' else '기본 행렬곱+직접 구현한 LayerNorm'
        diff=r['tt_vs_matched_cpu']['max_abs_fp32']
        match('MAPush 상위 정책','추가',f'실제 관측 {r["batch"]}개 · {setting}',160,1,pp(r,'cpu_'),None,pp(r,'tt_'),f'같은 구현의 CPU 대비 최대 행동 오차 {diff:.6g}.')
with (E/'latency.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['group','case','input','n','cpu_threads','cpu_p50_ms','cpu_p95_ms','resident_p50_ms','resident_p95_ms','roundtrip_p50_ms','roundtrip_p95_ms','scope']);w.writerows(rows)
scales={t:read('native/cpu-'+str(t)+'.json')['results'] for t in (8,16,32)}
with (E/'latency-cpu-threads.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['case','threads','n','p50_ms','p95_ms'])
    for k in ('mm32','mm256','mm1024','mm2048','openvla_action','openvla_vocab'):
        for t in (1,4,8,16,32):
            a=n[k]['paths']['cpu'+str(t)] if t<=4 else scales[t][k]
            w.writerow([k,t,a['n'],a['p50_us']/1000,a['p95_us']/1000])
for src,dst in [('policy/policy-latency-compact.zip','latency-mapush.zip'),('vision/grid-latency-evidence.zip','latency-grid.zip')]:
    shutil.copyfile(D/src,A/'code'/dst)
with ZipFile(A/'code/latency-native.zip','w',compression=ZIP_DEFLATED,compresslevel=9) as z:
    for f in ('bench.py','bench.log','run.sh','cpu_scale.py','prepare_inputs.py','results.json','cpu-8.json','cpu-16.json','cpu-32.json'):z.write(D/'native'/f,f)
    z.write(D/'../openvla/cpu_reference.py','original-capture/cpu_reference.py')
    z.writestr('README.txt','CPU/TTNN single-request latency, 2026-11-29 UTC. Milliseconds in the public table, microseconds in native results. Results.json contains raw samples and SHA-256 of measured weights and inputs. For OpenVLA use the public openvla/openvla-7b-finetuned-libero-spatial checkpoint, its safetensors index and LM head shard #4, and the seven actual hidden states in the separate latency-inputs.zip. Restore them with python prepare_inputs.py CHECKPOINT openvla-hidden.pt INPUTS. Then in a matching Blackhole TTNN 0.82.0/SFPI 7.93.0 environment run bench.py --openvla INPUTS. CPU scaling: pin a process to the desired physical cores with taskset and run cpu_scale.py N --fixtures INPUTS. Tests used PyTorch 2.14.1+cpu.\n')
