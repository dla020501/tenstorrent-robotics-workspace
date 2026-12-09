"""완료된 같은 seed의 요청 물성·readback 허용치·순수 quaternion 잡음·명령을 대조한다."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from ..report import atomic_json


def maximum_difference(left,right):
    if isinstance(left,dict):
        if set(left)!=set(right):raise ValueError('서로 다른 물성 key')
        return max((maximum_difference(left[k],right[k]) for k in left),default=0.)
    a=np.asarray(left,dtype=float);b=np.asarray(right,dtype=float)
    if a.shape!=b.shape:raise ValueError('서로 다른 물성 shape')
    return float(np.max(np.abs(a-b),initial=0.))


def completed_episodes(directory):
    return {json.loads(p.read_text())['seed']:p.parent for p in Path(directory).glob('episode-*/result.json')}


def compare_episode(left,right):
    a=json.loads((left/'result.json').read_text());b=json.loads((right/'result.json').read_text())
    if a['seed']!=b['seed']:raise ValueError('서로 다른 seed')
    if a['observation_profile']['profile']!='released_finetune' or b['observation_profile']['profile']!='released_finetune':
        raise ValueError('순수 quaternion 잡음 대조는 released_finetune abs에만 정의됨')
    ra=json.loads((left/'randomization.json').read_text());rb=json.loads((right/'randomization.json').read_text())
    ac={(v['kind'],v['attribute']):v for v in ra['property_checks']};bc={(v['kind'],v['attribute']):v for v in rb['property_checks']}
    if set(ac)!=set(bc):raise ValueError('서로 다른 readback 물성 항목')
    requested=max((maximum_difference(ac[k]['requested'],bc[k]['requested']) for k in ac),default=0.)
    checks=list(ac.values())+list(bc.values());readback_passed=all(v['passed'] and v['max_abs_readback_error']<=2e-5 for v in checks)
    readback_max=max(v['max_abs_readback_error'] for v in checks)
    with np.load(left/'policy_io.npz') as ia,np.load(right/'policy_io.npz') as ib:
        count=min(len(ia['actor_inputs']),len(ib['actor_inputs']))
        noise=maximum_difference(ia['actor_inputs'][:count,...,33:37],ib['actor_inputs'][:count,...,33:37])
    ma=json.loads((left/'measurements.json').read_text());mb=json.loads((right/'measurements.json').read_text())
    count=min(count,len(ma),len(mb));commands=maximum_difference([v['command'] for v in ma[:count]],[v['command'] for v in mb[:count]])
    # 종료 시간이 달라도 공통 구간까지만 외력 event를 비교한다.
    last_time=min(ma[count-1]['time'],mb[count-1]['time']) if count else 0.
    ea=[e for e in ra['external_force_events'] if e['time']<last_time-.02]
    eb=[e for e in rb['external_force_events'] if e['time']<last_time-.02]
    forces=ea==eb
    return {'seed':a['seed'],'backend':b['backend'],'requested_properties_max_difference':requested,
        'each_native_readback_passed':readback_passed,'max_readback_error':readback_max,
        'quaternion_abs_noise_max_difference':noise,'command_prefix_max_difference':commands,
        'external_force_events_equal_in_shared_window':forces,'shared_control_steps':count,
        'passed':bool(count and requested==0. and noise==0. and commands==0. and readback_passed and forces)}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('reference',type=Path)
    parser.add_argument('candidates',nargs='+',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();reference=completed_episodes(args.reference);rows=[];groups=[]
    for candidate in args.candidates:
        episodes=completed_episodes(candidate);shared=sorted(set(reference)&set(episodes))
        groups.append({'candidate':str(candidate),'common_completed_seeds':len(shared),'reference_completed':len(reference),'candidate_completed':len(episodes)})
        rows.extend(compare_episode(reference[s],episodes[s]) for s in shared)
    report={'groups':groups,'cases':rows,'passed':bool(rows) and all(r['passed'] for r in rows),
        'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_readback_tolerance':2e-5,
        'scope':'물성 요청값의 정확한 일치와 각 엔진 readback 허용치 통과를 별도로 검사한다. readback 전체 배열의 bitwise 일치를 주장하지 않는다. abs quaternion 잡음·명령·외력만 비교하며 궤적·학습·논문 성능 동등성은 별도다.'}
    atomic_json(args.output,report);print(json.dumps({'passed':report['passed'],'groups':groups},ensure_ascii=False))
    if not report['passed']:raise RuntimeError('완료된 공통 seed의 평가 조건 대조 실패 또는 완료 episode 없음')


if __name__=='__main__':main()
