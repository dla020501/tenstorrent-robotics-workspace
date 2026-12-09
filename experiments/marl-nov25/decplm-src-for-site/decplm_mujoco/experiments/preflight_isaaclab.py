"""원본 실행환경을 읽어서 검사한다. 설치·학습·장치 설정 변경은 하지 않는다.

통과는 논문 성능이나 원본 시뮬레이션 실행 성공을 뜻하지 않는다. 실제 사용할
Python에서 실행해야 하며, 다른 체크아웃을 지정해도 import 경로가 다르면 실패한다.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from ..paths import ROOT,OUTPUTS,HIGH_CHECKPOINT,LOW_EXPORTED

ISAACLAB_COMMIT='0b826f7297c617b8f2741c0a14764f68b9a07d0f'
PUBLIC_COMMIT='b6be5668f09b2838c99c3976fc34489149ab589c'
RSL_HASHES={'algorithms/ppo.py':'ec0286fdbdd30360b21f2bea314f676058793f9241649d30545d656a961a22a2',
            'storage/rollout_storage.py':'456450bbba03f9f5818f9ec43d2f3bd5d14d2d27f4bf2308838dd580f32ffcf0'}
ROBOT='drail_extensions/drail_extensions/research_bikram/assets/usds/go2/go2_d1_center_contact_pad_flat_corrected.usda'


def git(root,*args):
    result=subprocess.run(['git','-C',str(root),*args],capture_output=True,check=False)
    return result.stdout if result.returncode==0 else None


def module_origin(name):
    try:
        spec=importlib.util.find_spec(name)
        return str(Path(spec.origin).resolve()) if spec and spec.origin else None
    except (ModuleNotFoundError,ValueError):return None


def same_release(actual,expected):
    """4.5.0과4.5.0.0은 같은 release다. 다른 patch·개발판은 허용하지 않는다."""
    value=(actual or '').split('+')[0]
    if not re.fullmatch(r'\d+(?:\.\d+)*',value):return False
    def parts(text):
        result=[int(v) for v in text.split('.')]
        while len(result)>1 and result[-1]==0:result.pop()
        return result
    return parts(value)==parts(expected)


def asset_identity(root,relative):
    """LFS 포인터를 실제 가중치로 취급하지 않고 공개 git의 oid/내용과 대조한다."""
    path=root/relative;public=git(root,'show',PUBLIC_COMMIT+':'+relative)
    if not path.is_file() or public is None:return {'path':str(path),'passed':False,'reason':'파일 또는 공개 git 기준이 없습니다.'}
    data=path.read_bytes();match=re.search(rb'oid sha256:([0-9a-f]{64})',public)
    expected=match.group(1).decode() if match else hashlib.sha256(public).hexdigest()
    actual=hashlib.sha256(data).hexdigest();pointer=data.startswith(b'version https://git-lfs.github.com/spec/v1')
    return {'path':str(path),'bytes':len(data),'sha256':actual,'expected_public_sha256':expected,
            'is_lfs_pointer':pointer,'passed':not pointer and actual==expected}


def collect_facts(reference_root,isaaclab_root=None):
    origins={name:module_origin(name) for name in ['isaacsim','isaaclab','rsl_rl','drail_extensions']}
    versions={}
    for name in ['isaacsim','torch','rsl-rl-lib']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    lab_origin=Path(origins['isaaclab']) if origins['isaaclab'] else None
    if isaaclab_root is None and lab_origin:
        isaaclab_root=next((p for p in lab_origin.parents if (p/'.git').exists()),None)
    lab_root=Path(isaaclab_root).resolve() if isaaclab_root else None
    lab_commit=git(lab_root,'rev-parse','HEAD') if lab_root else None
    rsl_root=Path(origins['rsl_rl']).parent if origins['rsl_rl'] else None
    rsl_files={}
    for name,expected in RSL_HASHES.items():
        path=rsl_root/name if rsl_root else None
        actual=hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None
        rsl_files[name]={'sha256':actual,'expected_sha256':expected,'passed':actual==expected}
    changed=git(reference_root,'diff','HEAD','--name-only','--','drail_extensions','drail_learning','gitman.yaml')
    public_head=git(reference_root,'rev-parse','HEAD')
    assets=[asset_identity(reference_root,str(p.relative_to(ROOT))) for p in [HIGH_CHECKPOINT,LOW_EXPORTED]]
    assets.append(asset_identity(reference_root,ROBOT))
    try:
        import torch
        cuda_available=bool(torch.cuda.is_available());cuda_build=torch.version.cuda
    except ImportError:cuda_available=False;cuda_build=None
    return {'python':list(sys.version_info[:3]),'python_executable':sys.executable,'versions':versions,'module_origins':origins,
        'reference_root':str(reference_root),'public_head':public_head.decode().strip() if public_head else None,
        'original_source_changes':changed.decode().splitlines() if changed is not None else None,
        'isaaclab_root':str(lab_root) if lab_root else None,
        'isaaclab_commit':lab_commit.decode().strip() if lab_commit else None,
        'isaaclab_loaded_from_requested_root':bool(lab_origin and lab_root and lab_origin.is_relative_to(lab_root)),
        'drail_loaded_from_requested_root':bool(origins['drail_extensions'] and Path(origins['drail_extensions']).is_relative_to(reference_root/'drail_extensions')),
        'rsl_reference_files':rsl_files,'assets':assets,'cuda_available':cuda_available,'cuda_build':cuda_build,
        'nvidia_device_nodes':[str(p) for p in Path('/dev').glob('nvidia[0-9]*')]}


def assess(facts):
    """인접 버전이나 다른 import 경로를 원본 환경으로 통과시키지 않는다."""
    checks=[
        ('python_3_10',facts['python'][:2]==[3,10],'원본 setup_conda_env.sh의 Python3.10'),
        ('isaacsim_4_5',same_release(facts['versions']['isaacsim'],'4.5.0') and bool(facts['module_origins']['isaacsim']),'Isaac Sim4.5.0 설치·import 경로'),
        ('torch_2_5_1_cuda121',same_release(facts['versions']['torch'],'2.5.1') and facts['cuda_build']=='12.1','원본 설치 스크립트의 Torch2.5.1/cu121'),
        ('isaaclab_pin',facts['isaaclab_commit']==ISAACLAB_COMMIT and facts['isaaclab_loaded_from_requested_root'],'실제 import되는 Isaac Lab의 고정 commit'),
        ('rsl_rl_v2_3_0',set(facts['rsl_reference_files'])==set(RSL_HASHES) and all(v['passed'] for v in facts['rsl_reference_files'].values()),'실제 import되는 RSL PPO/storage의 v2.3.0 SHA'),
        ('public_reference_sources',facts['public_head']==PUBLIC_COMMIT and facts['original_source_changes']==[],'변경하지 않은 공개 DRAIL·학습 원본'),
        ('drail_import_origin',facts['drail_loaded_from_requested_root'],'실제 import되는 DRAIL 경로'),
        ('public_assets',len(facts['assets'])==3 and all(a['passed'] for a in facts['assets']),'상위/하위 정책·로봇 USD가 공개 git 내용/LFS oid와 일치'),
        ('nvidia_cuda_access',facts['cuda_available'] and bool(facts['nvidia_device_nodes']),'NVIDIA 장치와 CUDA 접근')]
    return [{'id':name,'passed':bool(passed),'requirement':description} for name,passed,description in checks]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root',type=Path,default=ROOT,help='수정하지 않은 공개 코드 체크아웃')
    parser.add_argument('--isaaclab-root',type=Path,help='실제로 import되는 고정 commit 체크아웃')
    parser.add_argument('--output',type=Path,default=OUTPUTS/'reproduction/original_runtime_preflight.json')
    args=parser.parse_args();reference=args.reference_root.resolve();facts=collect_facts(reference,args.isaaclab_root);checks=assess(facts)
    checkpoint=reference/HIGH_CHECKPOINT.relative_to(ROOT)
    command=[sys.executable,str(reference/'drail_extensions/drail_extensions/research_bikram/scripts/play.py'),
        '--task','Go2-D1-MARL-Box-Reach-Touch-Lift-and-Move-Finetuning-Play-v0','--headless',
        '--num_envs','1','--device','cuda:0','--video','--video_length','750',
        'agent.device=cuda:0','agent.seed=42','agent.raw_checkpoint='+str(checkpoint)]
    value={'checked_at':datetime.now(timezone.utc).isoformat(),'passed':all(c['passed'] for c in checks),
        'checks':checks,'facts':facts,'original_play_command':command,'execution_verified':False,'paper_reproduced':False,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'실제로 사용할 Python·원본 코드·가중치의 읽기 전용 사전 검사. Play 부모 설정은 keyboard command로 바뀐다. 이 명령의 GPU 실행·headless keyboard 동작과 논문500회 평가를 검증한 것은 아니다.',
        'still_required':['학습 당시 env/agent 설정과 논문 정책 변형','Gaussian 표준편차·공식 metric/drop 정의']}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'passed':value['passed'],'unmet':[c['id'] for c in checks if not c['passed']],
        'output':str(args.output),'execution_verified':False},ensure_ascii=False))
    return 0 if value['passed'] else 2


if __name__=='__main__':sys.exit(main())
