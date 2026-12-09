"""반복 평가의 실제 진행 상태와 전체 episode 집계. PhysX/NPU import는 하지 않는다."""
import json
import math
import os
from pathlib import Path
import numpy as np
from .paths import OUTPUTS


def batch_records():
    rows=[]
    try:
        audit=json.loads((OUTPUTS/'reproduction/material_contract.json').read_text())
        materials={audit[k]['scene_sha256']:audit[k] for k in ['before','after']}
    except (OSError,ValueError,KeyError):materials={}
    for path in sorted((OUTPUTS/'reproduction/evaluation_batches').glob('*/batch.json'),reverse=True):
        try:row=json.loads(path.read_text())
        except (OSError,ValueError):continue
        if row.get('status')=='running':
            try:
                pid=row['pid'];os.kill(pid,0)
                if b'batch_physx_evaluation' not in Path(f'/proc/{pid}/cmdline').read_bytes():row['status']='interrupted'
            except (ProcessLookupError,FileNotFoundError,KeyError):row['status']='interrupted'
        row['artifact_prefix']='/artifacts/reproduction/evaluation_batches/'+path.parent.name
        row['material_contract']=materials.get(row.get('scene_sha256'))
        try:row['stop_reason']=json.loads((path.parent/'stop_reason.json').read_text())['reason']
        except (OSError,ValueError,KeyError):pass
        rows.append(row)
    return rows


def wilson_interval(count,total):
    if not total:return None
    z=1.95996398454;p=count/total;denominator=1+z*z/total
    center=(p+z*z/(2*total))/denominator
    width=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return [100*max(0.,center-width),100*min(1.,center+width)]


def aggregate_episodes(results,requested):
    total=len(results);valid=[r['tracking'] for r in results if r.get('tracking',{}).get('samples',0)>0]
    samples=sum(r['samples'] for r in valid)
    summary={'requested_episodes':requested,'completed_episodes':total,'tracking_samples':samples,
             'episodes_without_tracking_window':total-len(valid),'paper_reproduced':False,
             'definition_verified_against_paper':False,'mean_episode_metrics':{},'pooled_metrics':{},
             'robot_failures':sum(bool(r.get('robot_failure')) for r in results),
             'payload_threshold_sensitivity':[],
             'scope':'독립 CPU PhysX·배포 uniform 노이즈의 후보 평가. Gaussian std·배포 정책 변형·논문 metric 정의는 미확인.'}
    for key in ['linear_vector_rmse_m_s','linear_component_rmse_m_s','angular_rmse_rad_s','angular_mae_rad_s','height_rmse_m','height_mae_m']:
        values=np.array([r[key] for r in valid])
        if len(values):
            mean=float(values.mean());stderr=float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None
            summary['mean_episode_metrics'][key]={'mean':mean,'standard_error':stderr,
                'normal_95_ci':None if stderr is None else [mean-1.96*stderr,mean+1.96*stderr],'episodes':len(values)}
    if samples:
        for name,source in [('linear_vector_rmse_m_s','sum_squared_linear_error'),('angular_rmse_rad_s','sum_squared_angular_error'),('height_rmse_m','sum_squared_height_error')]:
            summary['pooled_metrics'][name]=math.sqrt(sum(r[source] for r in valid)/samples)
    if total:
        summary['robot_failure_percent']=100*summary['robot_failures']/total
        summary['robot_failure_wilson_95_percent']=wilson_interval(summary['robot_failures'],total)
    for threshold in [.02,.05]:
        below=never=0
        for result in results:
            row=next((r for r in result.get('tracking',{}).get('payload_threshold_sensitivity',[]) if r['threshold_m']==threshold),None)
            # 추적 구간 전에 종료된 episode를 성공으로 세거나 집계에서 빼지 않는다.
            below+=int(row is None or row['any_below_threshold_in_window'])
            never+=int(row is None or row['never_lifted_in_window'])
        summary['payload_threshold_sensitivity'].append({'threshold_m':threshold,'any_below_or_no_window_episodes':below,
            'never_lifted_or_no_window_episodes':never,'any_below_percent':100*below/total if total else None,
            'wilson_95_percent':wilson_interval(below,total),
            'rule':'5초 이후 한 번이라도 기준 미만이거나 5초 전에 종료됨. 논문 드롭 정의로 확인된 값이 아님.'})
    return summary
