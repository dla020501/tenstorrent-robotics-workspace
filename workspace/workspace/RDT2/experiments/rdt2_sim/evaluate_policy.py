"""Closed-loop RDT2-FM policy evaluation on actual rendered MuJoCo observations."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER',None)

import torch
import ttnn
import ttml
from PIL import Image
from tenstorrent.fm_policy import NativeFMPolicy
from tenstorrent.verify_fusion_device import device_handles


def save(root,phase,report):
    target=root/(phase+'.json');temporary=target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report,indent=2)+'\n');os.replace(temporary,target)


def main(phase='pretrained'):
    base_phase=phase.removesuffix('_matrix_core')
    assert base_phase in ['pretrained','real_finetuned','sim_finetuned','sim_finetuned_low_lr','sim_finetuned_short_yaw','sim_finetuned_short_yaw_final']
    matrix_core=phase.endswith('_matrix_core')
    final_test=base_phase=='sim_finetuned_short_yaw_final'
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108');episodes=[]
    if final_test:assert not (root/(phase+'.json')).exists(),'Final test already has an attempt; preserve it.'
    controls=json.loads((root/'sim_controls.json').read_text())
    assert controls['completed'] and controls['expert_successes']==3 and controls['expert_stable_successes']==3 and controls['no_motion_successes']==0
    paths=[*[Path('experiments/rdt2_sim')/p for p in ['evaluate_policy.py','worker.py','bridge.py']],*Path('tenstorrent').glob('*.py'),
        *Path('tenstorrent/kernels').rglob('*.cpp'),*Path('tenstorrent/kernels').rglob('*.hpp')]
    if matrix_core:
        qualification=json.loads((root/'frozen_matrix_core_validation.json').read_text())
        assert qualification['passed'] and qualification['speedup']>1 and qualification['all_declared_sources_unchanged']
        attention_qualification=json.loads((root/'frozen_attention_validation.json').read_text())
        assert attention_qualification['passed'] and attention_qualification['speedup']>1 and attention_qualification['all_declared_sources_unchanged']
        paths.extend([Path('experiments/rdt2_sim/frozen_matrix_core.py'),Path('experiments/rdt2_sim/frozen_attention.py')])
        assert all(hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h for n,h in qualification['source_sha256'].items())
        assert all(hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h for n,h in attention_qualification['source_sha256'].items())
    report={'completed':False,'pid':os.getpid(),'phase':phase,'episodes':episodes,'policy_queries':[],
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'source':'actual native NativeFMPolicy; CPU only renders physics and maps controls',
        'task_distribution':'held-out seeds of simulated training task' if base_phase.startswith('sim_finetuned') else 'out-of-distribution relative to real UR5e shard fine-tuning',
        'robot':'two UR5e with Robotiq85 simulated grippers; UMI width range calibrated to pad distances',
        'success_criterion':'unmodified robosuite TwoArmLift._check_success: pot bottom > table top +0.10m',
        'seeds':[223,227,229,233,239] if final_test else [11,29,47],
        'evaluation_role':'once-only preregistered final holdout' if final_test else 'repeated development evaluation',
        'horizon':600,'control_frequency':30,'action_chunk':24,
        'state_input':'zeros, matching original RDT2 training/deployment contract','stage':'opening PCI5'}
    save(root,phase,report);assert not device_handles()
    weights=None
    if base_phase!='pretrained':
        training_path={'real_finetuned':'training.json','sim_finetuned':'sim_training.json',
            'sim_finetuned_low_lr':'sim_low_lr_extension/sim_training.json','sim_finetuned_short_yaw':'short_yaw_run/sim_training.json',
            'sim_finetuned_short_yaw_final':'short_yaw_run/sim_training.json'}[base_phase]
        training=json.loads((root/training_path).read_text())
        assert training.get('passed',training.get('completed',False))
        path=Path(training['trained_weights']['path'])
        assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==training['trained_weights']['sha256']
        weights=torch.load(path,weights_only=True,mmap=True,map_location='cpu');report['trained_weights']=training['trained_weights']
    final_cpu={}
    if final_test:
        reference=json.loads((root/'short_yaw_final_cpu_reference.json').read_text());assert reference['completed']
        assert reference['trained_weights']==report['trained_weights'] and reference['seeds']==report['seeds']
        path=root/'short_yaw_final_cpu_reference.pt'
        assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==reference['evidence_sha256']
        assert hashlib.file_digest((root/'final_test_registration.json').open('rb'),'sha256').hexdigest()==reference['registration_sha256']
        final_cpu={case['seed']:case for case in torch.load(path,weights_only=True,map_location='cpu')}
        report['final_test_registration_sha256']=reference['registration_sha256'];report['final_initial_cpu_comparisons']=[]
    context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0]);process=None
    try:
        assert device_handles()==[5];device=context.get_device()
        report['stage']='staging actual NativeFMPolicy';save(root,phase,report)
        policy=NativeFMPolicy(device,weights=weights);del weights
        if matrix_core:
            from experiments.rdt2_sim.frozen_attention import MatrixCoreAttentionVision,MatrixCoreAttentionLanguage
            policy.conditioner.vision.__class__=MatrixCoreAttentionVision
            policy.conditioner.language.__class__=MatrixCoreAttentionLanguage
            report['conditioner_backend']='qualified frozen BF16 matrix-core projections and TTNN SDPA; FP32 expert unchanged'
            report['conditioner_qualification_sha256']=hashlib.file_digest((root/'frozen_matrix_core_validation.json').open('rb'),'sha256').hexdigest()
            report['attention_qualification_sha256']=hashlib.file_digest((root/'frozen_attention_validation.json').open('rb'),'sha256').hexdigest()
        else:report['conditioner_backend']='original SFPU projections'
        with (root/(phase+'_physics.log')).open('w') as log:
            process=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.worker'],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
            for seed in report['seeds']:
                process.stdin.write(json.dumps({'command':'reset','seed':seed,'label':phase})+'\n');process.stdin.flush()
                observation=json.loads(process.stdout.readline());query=0
                while not observation['done']:
                    report['stage']=f'{phase} seed{seed} frame{observation["steps"]}/600';save(root,phase,report)
                    image=Image.open(observation['image']).convert('RGB')
                    # Common random numbers between pretrained/finetuned policies.
                    generator=torch.Generator().manual_seed(20261108+seed*1000+query)
                    noise=torch.randn((1,24,20),generator=generator)
                    ttnn.synchronize_device(device);start=time.monotonic()
                    output=policy.predict(image,observation['instruction'],torch.zeros(20),noise)
                    ttnn.synchronize_device(device);seconds=time.monotonic()-start
                    actions=ttnn.to_torch(output['actions']).reshape(24,20)
                    assert bool(torch.isfinite(actions).all())
                    record={'seed':seed,'query':query,'image':observation['image'],'seconds':seconds,
                        'action_min':float(actions.min()),'action_max':float(actions.max())}
                    report['policy_queries'].append(record)
                    if final_test and query==0:
                        cpu=final_cpu[seed]
                        assert hashlib.file_digest(open(observation['image'],'rb'),'sha256').hexdigest()==cpu['image_sha256']
                        assert observation['metrics']['initial_state_qpos']==cpu['initial_state_qpos'] and torch.equal(noise,cpu['noise'])
                        actual=ttnn.to_torch(output['normalized_actions']).reshape(1,24,20).double();expected=cpu['normalized'].double()
                        error=float((actual-expected).norm()/expected.norm().clamp_min(1e-30))
                        report['final_initial_cpu_comparisons'].append({'seed':seed,'same_image_state_noise':True,
                            'normalized_nrmse':error,'normalized_max_abs':float((actual-expected).abs().max()),'existing_nrmse_gate':.03})
                        torch.testing.assert_close(actual,expected,atol=.04,rtol=.04);assert error<=.03
                    if query==0 and seed==11:
                        torch.save({'image':observation['image'],'instruction':observation['instruction'],'noise':noise,
                            'actions':actions,'normalized':ttnn.to_torch(output['normalized_actions']).reshape(1,24,20)},root/(phase+'_first_policy.pt'))
                        reference_path=root/(base_phase+'_cpu_reference.json')
                        if reference_path.exists():
                            reference=json.loads(reference_path.read_text())
                            if reference['completed']:
                                same_image=hashlib.file_digest(open(observation['image'],'rb'),'sha256').hexdigest()==reference['image_sha256']
                                assert same_image,'CPU reference image differs from current simulator image'
                                cpu=torch.load(root/(base_phase+'_cpu_reference.pt'),weights_only=True)
                                actual=ttnn.to_torch(output['normalized_actions']).reshape(1,24,20).double()
                                expected=cpu['normalized'].double()
                                report['first_sim_image_cpu_comparison']={'same_image_and_noise':same_image and torch.equal(noise,cpu['noise']),
                                    'normalized_nrmse':float((actual-expected).norm()/expected.norm().clamp_min(1e-30)),
                                    'normalized_max_abs':float((actual-expected).abs().max()),'existing_nrmse_gate':.03}
                                assert report['first_sim_image_cpu_comparison']['same_image_and_noise']
                                torch.testing.assert_close(actual,expected,atol=.04,rtol=.04)
                                assert report['first_sim_image_cpu_comparison']['normalized_nrmse']<=.03
                    process.stdin.write(json.dumps({'command':'chunk','actions':actions.tolist()})+'\n');process.stdin.flush()
                    observation=json.loads(process.stdout.readline());query+=1;context.reset_graph()
                    save(root,phase,report);print(json.dumps({'seed':seed,'query':query,'latency':seconds,'metrics':observation['metrics']}),flush=True)
                episodes.append(observation['metrics']);save(root,phase,report)
            process.stdin.write(json.dumps({'command':'close'})+'\n');process.stdin.flush();process.stdin.close();assert process.wait()==0
        report['successes']=sum(e['success'] for e in episodes);report['success_rate']=report['successes']/len(episodes)
        report['stable_successes']=sum(e['stable_success'] for e in episodes);report['stable_success_rate']=report['stable_successes']/len(episodes)
        report['stable_success_criterion']='15 consecutive30Hz frames with original environment success AND both grippers grasping their handles'
        times=sorted(q['seconds'] for q in report['policy_queries'])
        report['latency_median_seconds']=times[len(times)//2]
        report['latency_p95_seconds']=times[min(len(times)-1,int(.95*len(times)))]
        report['all_declared_sources_unchanged']=all(hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h for n,h in report['source_sha256'].items())
        assert report['all_declared_sources_unchanged'];report.update(completed=True,stage='closed-loop simulation episodes complete')
    finally:
        if process is not None and process.poll() is None:
            process.stdin.write(json.dumps({'command':'close'})+'\n');process.stdin.flush();process.stdin.close();process.wait()
        context.reset_graph();ttml.close_device_mesh();save(root,phase,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256','policy_queries']},indent=2),flush=True)


if __name__=='__main__':main()
