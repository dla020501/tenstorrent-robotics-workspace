"""Build a compact archive for inspecting measurements and the original porting changes on the study workstation."""
from pathlib import Path
import hashlib,zipfile,json,math,re
root=Path(__file__).resolve().parent
out=Path('/workspace/workspace/outputs/vla7');prev=out.parent/'tt_research_readiness'
def strict(v):
    if isinstance(v,float) and not math.isfinite(v):return str(v).replace('inf','Infinity')
    if isinstance(v,list):return [strict(a) for a in v]
    if isinstance(v,dict):return {k:strict(a) for k,a in v.items()}
    return v
def write(z,p,name):
    if p.suffix=='.json':z.writestr(name,json.dumps(strict(json.loads(p.read_text())),indent=2,allow_nan=False,ensure_ascii=False))
    elif p.suffix in ('.run','.log','.txt'):
        txt=p.read_text(errors='replace')
        txt=re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',txt)
        txt=re.sub(r'\bhf_[A-Za-z0-9]{16,}\b','[redacted]',txt)
        z.writestr(name,txt)
    else:z.write(p,name)
with zipfile.ZipFile(out/'evidence.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    z.writestr('읽어주세요.txt','''2026-11-24 Blackhole Galaxy 연구 검증 기록
results.csv에는 19개 모델의 주 비교가 있고 study_results.json에는 교차 평가, seed, 오차, 전체 모델 실험이 있습니다.
train과 eval은 각각 학습 장치와 정책을 평가한 장치입니다. 주 비교의 tt는 모델별로 표에 지정한 부분을 TTNN에서 실행했습니다. 시뮬레이터는 CPU입니다.
각 원본 수치 파일은 measured/에, 장치 예외와 프로그램 로그는 logs/에 있습니다. JSON 비유한수는 문자열로 표기했습니다.
ports/의 실험 스크립트는 이 워크스테이션의 학습·체크포인트·시뮬레이터 경로를 사용합니다. 새 머신에 자동 설치하는 패키지는 아닙니다.
provenance.json에 소스 커밋과 실제 가중치 체크섬이 있습니다. 데이터와 대용량 가중치는 압축파일에 넣지 않았습니다.
tenstorrent/tt-metal의 π₀와 OpenVLA 수정은 별도 patch로 보존했습니다. 공개 구현이 지원한다고 보고한 수치와 이 머신에서 측정한 수치는 구분됩니다.
대표 실행 위치는 /data/s2/minseok/vla7이며, 호스트 엔트리 포인트와 의존 경로는 ports/실행환경.txt에 있습니다.
''')
    for f in [out/'report.ko.md',out/'results.csv',out/'study_results.json',out/'provenance.json',out/'environment.json']:
        write(z,f,f.name)
    for f in sorted(out.glob('*.json')):
        if f.name not in ('study_results.json','provenance.json','environment.json','github_tree_index.json'):write(z,f,'measured/'+f.name)
    for name in ('smol_cpu','smol_tt'):
        for f in (out/name).iterdir():write(z,f,'measured/'+name+'/'+f.name)
    for f in sorted(root.glob('*.py')):
        if f.name not in ('matrix_info.py','relocate_smol_cache.py'):z.write(f,'ports/'+f.name)
    for f in [root/n for n in ('pi0_blackhole.patch','openvla_blackhole.patch','ggml-port.patch','hook.h','base_env.sh','human_isaac_env.sh','flow_simenv.sh','launch.sh','commands.txt')]:
        z.write(f,'ports/'+('실행환경.txt' if f.name=='commands.txt' else f.name))
    for f in [Path('/workspace/workspace/tt_smolvla')/k for k in ('tt_backend.py','model.py','data.py','native_vision.py','runtime.py')]:
        z.write(f,'ports/host/tt_smolvla/'+f.name)
    helper=Path('/workspace/vla-jepa-base-p150/demo/harness/libero_client.py')
    if helper.exists():z.write(helper,'ports/host/libero_client.py')
    for f in [out/'github_tree_index.json',out/'github_paths.json.gz',out/'github_matched_paths.json.gz',prev/'inventory.py',prev/'github.csv',prev/'huggingface.csv',prev/'hf_scan.json.gz',prev/'hf_trees.json.gz',prev/'inventory.log']:
        write(z,f,'inventory/'+f.name)
    for nm in ('comparison.json','wm_checked_three.json','wm_hybrid.json','wm_probe.py','wm_hybrid.py','bundle.sh','skill_tests.log','hopper_sfpi/outcome.json','hopper_sfpi/config.json'):
        f=prev/nm;write(z,f,'prior/'+nm)
    logpaths=set()
    for pat in ('*residual.run','*torch.run','pi0_native*run','official_*run','r4_entry7.run','rft_author.run','rft_world_worker.run','rinf_default.run','entry-*.log','dream_retrained*run','edge_roll*run','smol_native*run','openvla*.run','*mask24*','flow*.run','act_*run','act_first*.txt','dex*.run','divla*.run','human*.run','diffusion*.run','smol_matched.run','edge_port.run','rl_trials.run','rl.run','rl_roll*run','rl*sim','rl_save.run','rl_parity.run','openvla_live_bt*','isaac_*run','act_corpus.run','act_relearned.run','multi_*run','github_trees.run','openvla_duplicate_stop.txt','driver_stack_2430444.txt','stack_*py.txt','stack_dual_threads.txt','hardware_attempts*','official_openvla_slow_stop*','dream_save.run','pi0_save.run','merge_tall2.run'):
        logpaths.update((root/'logs').glob(pat))
    for f in sorted(logpaths):
        if f.is_file():write(z,f,'logs/'+f.name)
    z.write(root/'make_evidence.py','make_evidence.py')
with zipfile.ZipFile(out/'evidence.zip') as z:assert z.testzip() is None
print(out/'evidence.zip',(out/'evidence.zip').stat().st_size)
