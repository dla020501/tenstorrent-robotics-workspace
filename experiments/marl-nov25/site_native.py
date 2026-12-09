from pathlib import Path
import difflib,json,hashlib,shutil
import numpy as np


def native_record(r,files,b,u,read,sha,film,label,summarize,work):
    native=read(b/'native_experiment.json')
    online=read(b/'native_online.json')
    up=u/'native_upper'
    target=work/'outputs/vla-web/dist/data'
    for source,public in [(up/'native_upper_port.zip','mapush-upper-physx-source.zip'),(u/'upper_port.zip','mapush-upper-mujoco-source.zip'),(u/'upper_data.zip','mapush-upper-mujoco-data.zip'),(up/'native_upper_data.zip','mapush-upper-physx-data.zip')]:
        shutil.copy2(source,target/public)
    p1='Isaac Gym CPU PhysX · 중간 정책' 
    p2='Isaac Gym CPU PhysX · 상위 정책'
    for p in [*b.glob('native*.sh'),*b.glob('native*.py'),*b.glob('run_author*.sh'),*b.glob('render_native*.py'),*b.glob('native*.json'),*b.glob('*300*.json'),*b.glob('*300*.py'),*b.glob('*.patch'),
              b/'native/official_entry.py',b/'native/mid_probe.py',b/'native/server.py',b/'native/probe_cpu.py',b/'native_author300.log',b/'native_official_eval.log',b/'native_official_cuda_error.log']:
        if p.is_file():files['mid/'+str(p.relative_to(b))]=p
    patch=[]
    for p in sorted((b/'native/upstream').rglob('*.py')):
        if p.is_symlink():continue
        rel=p.relative_to(b/'native/upstream')
        orig=work/'MAPush'/rel
        if orig.is_file() and orig.read_bytes()!=p.read_bytes():
            patch+=list(difflib.unified_diff(orig.read_text().splitlines(True),p.read_text().splitlines(True),
                                        'a/'+str(rel),'b/'+str(rel)))
    assert patch
    (b/'native-cpu.patch').write_text(''.join(patch))
    files['mid/native-cpu.patch']=b/'native-cpu.patch'
    for p in [*up.glob('*.py'),*up.glob('*.sh'),*up.glob('*.json'),*up.glob('*.log'),*up.glob('*.md'),*up.glob('*.jit'),*up.glob('*.pt')]:
        if p.stat().st_size<1300000:files['upper/native/'+p.name]=p
    for e in native['episodes']+online['episodes']:
        tr={'original':'pretrained'}.get(e['trained_on'],e['trained_on']);ev=e['evaluated_on']
        protocol=p1 if tr!='tt-online' else 'Isaac Gym CPU PhysX · 온라인 수집'
        f=b/e['trajectory']; assert sha(f)==e['trajectory_sha256']
        ref='mid/native_runs/'+f.stem.split('-env')[0]+'.json'
        files[ref]=f.parent/(f.stem.split('-env')[0]+'.json')
        act=np.load(f)['actions']
        ep=dict(protocol=protocol,train=tr,eval=ev,seed=e['seed'],slot=e['env_index'],success=e['success'],steps=e['steps'],
            initial_hash=e['initial_sha256'],action_hash=hashlib.sha256(act.astype('<f4').tobytes()).hexdigest(),
            label=label(protocol,tr,ev),metric_text=('성공' if e['success'] else '실패')+f" · {e['steps']}스텝",ref=ref,
            video_code=['mid/native/server.py','mid/native_experiment.py','mid/render_native.py'],
            **film(b/e['video'],'marl-native-mid-'+Path(e['video']).stem))
        r['episodes'].append(ep)
    for tr,trained in [('pretrained','released'),('cpu','updated_cpu'),('tt','updated_tt')]:
        for ev in ['cpu','tt']:
            for slot in range(4):
                stem=f'eval_{ev}_{trained}_{slot}'
                row=read(up/(stem+'.json'))
                ref='upper/native/'+stem+'.json'
                r['episodes'].append(dict(protocol=p2,train=tr,eval=ev,seed=row['seed'],slot=slot,success=row['success'],
                    steps=row['steps'],initial_hash=row['start_sha256'],label=label(p2,tr,ev),
                    metric_text=('성공' if row['success'] else '실패')+f" · {row['steps']}스텝",ref=ref,
                    video_code=['upper/native/eval_native.py','upper/native/physics_server38.py','upper/native/render_native.py'],
                    **film(up/'media'/(stem+'.mp4'),'marl-native-upper-'+stem)))
    r.update(transfer_arms=r['arms'],native_upper=summarize(r['episodes'],p2,'상위 · 4환경'),
        arms=summarize(r['episodes'],p1,'중간 · 16환경'),short_scope='중간 actor·critic, 고정 전이 PPO 10회',
        environment='두 Go1 · Isaac Gym CPU PhysX',scope='저자의 Go1Object 및 상·중위 래퍼에서 두 Go1가 실제 PhysX 접촉을 통해 상자를 밀었다. 두 정책을 각각 포팅·학습하고 MuJoCo 전이 실험과 비교했다.',
        protocol='저자 Isaac Gym 중간 정책. 초기화 시드 410–413마다 4환경, 총 16개의 첫 에피소드에서 저자의 finished_buf로 채점했다. 네 조합에 같은 1,600개 학습 전이를 제공했다. 분모 16은 초기 환경 수다.',
        parity_value=f"{native['same_weight']['original']['executed_velocity_command']['mae']:.6g}",parity_unit='원본 환경 구동 명령 MAE',
        finding='원본 Isaac Gym 상위 정책의 공개 가중치는 같은 4환경에서 CPU 2/4, NPU 1/4였다. NPU로 PPO를 수행한 뒤에는 CPU 1/4, NPU 2/4였다.',
        film_note='Isaac Gym 영상은 저장한 실제 PhysX 관절·물체 상태를 재생한 것이다. MuJoCo 전이 영상은 해당 장면의 관절 궤적 재생 또는 실행 중 녹화다. 시드와 환경 번호로 같은 초기 상태를 찾을 수 있다.')
    r['limits'][0]=['원본 실행의 GPU 강제 지정','원본이 CUDA 텐서를 강제해 CPU CLI 옵션만으로는 실행되지 않았다. headless 그래픽과 장치 지정을 수정한 뒤 원본 PhysX 환경과 래퍼를 구동했고 상위 정책은 동일 가중치로 성공한 환경 수가 갈렸다.']
    r['code_groups']={'저자 Isaac Gym CPU 포팅·실행':['mid/native-cpu.patch','mid/native/mid_probe.py','mid/native/server.py','mid/native_client.py','mid/native_experiment.py','mid/render_native.py','mid/run_author300.sh','mid/native_author300.log'],'원본 환경 상위 정책':['upper/native/upper_env38.py','upper/native/physics_server38.py','upper/native/eval_native.py','upper/native/native_replay.py','upper/native/replay.json','upper/native/precision_stages.json','upper/native/validation.log','upper/native/unchanged_cli.log','upper/native/render_native.py','upper/native/NATIVE_README.md'],**r['code_groups']}

def calculator_record(r,files,b,read,film,dist):
    import csv
    official=read(b/'author300_primary.json')
    assert official['paired']['initial_hash_matches']==300 and official['paired']['n']==300
    examples=[];fieldrows=[]
    for f in sorted((b/'author_runs').glob('*.json')):
        study=read(f)
        ref='mid/author_runs/'+f.name;files[ref]=f
        if 'rows' not in study:continue
        assert len(study['rows'])==300 and study['count']==sum(e['success'] for e in study['rows'])
        for e in study['rows']:
            istt=study['backend']=='tt'
            ev='tt' if istt else 'cpu'
            protocol=f"저자 300환경 · subscenes {study['subscenes']}"
            ident=None
            if e.get('video'):
                ident='marl-'+Path(e['video']).stem
                examples.append(dict(protocol=protocol,train='pretrained',eval=ev,seed=study['seed'],slot=e['env_index'],
                    initial_hash=e['initial_sha256'],success=e['success'],steps=e['steps'],metric_text=('성공' if e['success'] else '실패')+f" · {e['steps']}스텝",
                    label='300환경 · 공개 가중치 → '+('NPU' if istt else 'CPU')+' 평가',ref=ref,
                    video_code=['mid/author_compare.py','mid/native/author_instrument.py','mid/render_native.py'],
                    **film(b/e['video'],ident)))
            fieldrows.append([study['seed'],e['env_index'],study['num_threads'],study['subscenes'],ev,e['steps'],e['success'],e['initial_sha256'],e['distance_m'],('media/'+ident+'.mp4') if ident else ''])
    dest=dist/'data/mapush-calculator.csv'
    with dest.open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['seed','environment_index','threads_arg','subscenes','evaluation','steps','success','initial_sha256','terminal_distance_m','video'])
        writer.writerows(fieldrows)
    r['group_films']=examples
    r['calculator_episodes']=len(fieldrows)
    files['mid/author_compare.py']=b/'author_compare.py';files['mid/native/author_instrument.py']=b/'native/author_instrument.py'
    files['mid/author300_primary.json']=b/'author300_primary.json'
    files['mid/author300.json']=b/'author300.json'
    files['mid/author-calculator.csv']=dest
    r['code_groups']['300환경 저자 calculator']=['mid/author_compare.py','mid/native/author_instrument.py','mid/author300_primary.json','mid/author300.json','mid/author_runs/author-cpu-seed0.json','mid/author_runs/author-tt-seed0.json']
    r['finding']='저자의 300환경 평가에서 같은 공개 가중치로 CPU 174/300, NPU 169/300이 성공했다. 상위 정책에서는 같은 장면에서 학습 가중치에 따라 장치별 성공 방향이 바뀌었다.'
