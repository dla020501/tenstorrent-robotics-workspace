"""Audit completed CPU experiments and consolidate their measured scope."""
import hashlib
import json
import math
from datetime import datetime,timezone
from pathlib import Path


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/paper_cpu_20261108')
    first=Path('/data/s2/minseok/rdt-paper-cpu');repo=first/'RoboticsDiffusionTransformer'
    tasks=['PushCube-v1','PickCube-v1','StackCube-v1','PegInsertionSide-v1','PlugCharger-v1']
    episodes=[];queries=[];summary={}
    for task in tasks:
        path=first/('plug_sparse_compat' if task=='PlugCharger-v1' else 'results')/task/'results.json'
        data=json.loads(path.read_text());assert data['completed'] and data['all_declared_sources_unchanged']
        assert data['cpu_process_npu_access_denied'] and not data['cuda_available']
        assert [row['seed'] for row in data['episodes']]==list(range(20241201,20241226))
        assert all(row['success'] or row['steps']==400 for row in data['episodes'])
        for source,digest in data['source_sha256'].items():
            target=Path(source) if Path(source).is_absolute() else repo/source
            assert hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==digest
        records=data['episodes'];episodes.extend(records);queries.extend(data['policy_queries'])
        successes=sum(row['success'] for row in records);p=successes/25;z=1.959963984540054
        center=(p+z*z/50)/(1+z*z/25);radius=z*math.sqrt(p*(1-p)/25+z*z/(4*25*25))/(1+z*z/25)
        times=sorted(row['seconds'] for row in data['policy_queries'])
        summary[task]={'trials':25,'successes':successes,'success_rate':p,'wilson95_interval':[center-radius,center+radius],
            'latency_median_seconds':times[len(times)//2],'source_report':str(path),
            'source_report_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),
            'reward_mode':'sparse' if task=='PlugCharger-v1' else 'dense'}
    combined={'completed':True,'scope':'RDT-1B published ManiSkill checkpoint,CPU inference only,one policy RNG seed x25trials x5tasks',
        'training_updates_this_cpu_series':0,'cpu_process_npu_access_denied':True,'npu_executions':0,'cuda_executions':0,
        'summary':summary,'episodes':episodes,'policy_queries':queries,
        'original_dense_plug_attempt':'Failed before policy execution:ManiSkill3.0.1 does not support dense reward forPlugCharger. Preserved original attempt; separately executed supported sparse reward without changing success.',
        'full_original_250trial_per_task_benchmark_reproduced':False,
        'cpu_resource_priority':json.loads((first/'cpu_training_resource_priority.json').read_text()),
        'latency_scope':'CPU affinity reduced during evaluation to prioritize direct RDT2 CPU training; timings include concurrent load',
        'updated_utc':datetime.now(timezone.utc).isoformat()}
    assert len(episodes)==125
    (first/'results/results.json').write_text(json.dumps(combined,indent=2)+'\n')
    for name in ['rdt2_cpu_results','rdt2_official_versions','camera_order_fixed_cpu']:
        data=json.loads((root/(name+'.json')).read_text());assert data['completed'] and data['cpu_process_npu_access_denied']
        for source,digest in data['source_sha256'].items():
            target=Path(source) if Path(source).is_absolute() else Path('/workspace/workspace/RDT2')/source
            assert hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==digest
    camera=json.loads((root/'camera_order_fixed_cpu.json').read_text())
    closeout={'completed':True,'updated_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Offline public RDT2 checkpoint checks and published RDT-1B inference benchmark; direct CPU training is a separate experiment',
        'training_updates_in_these_inference_evaluations':0,
        'direct_cpu_training_report':'/data/s2/minseok/rdt2-assets/evidence/cpu_training_20261108/training.json',
        'rdt2_official_cpu_summary':json.loads((root/'rdt2_official_versions.json').read_text())['summary'],
        'rdt2_valid_stationary_baseline':json.loads((root/'rdt2_stationary_baseline.json').read_text())['summary'],
        'rdt2_confirmed_interface_error':'Historical simulator concatenated right-left instead of published left-right',
        'rdt2_corrected_camera_pretrained_cpu':{'trials':3,'successes':camera['successes'],'stable_successes':camera['stable_successes']},
        'rdt1b_summary':summary,'rdt2_pretrained_corrected_camera_task_success_demonstrated':camera['stable_successes']>0,
        'physical_robot_test_performed':False,'global_porting_goal_complete':False}
    (root/'cpu_series_closeout.json').write_text(json.dumps(closeout,indent=2)+'\n');print(json.dumps(closeout,indent=2))


if __name__=='__main__':main()
