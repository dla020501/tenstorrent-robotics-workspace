"""Publish only completed supplemental weights, runs and fixed-input records."""
from pathlib import Path
import json,subprocess,statistics
from package import R,read,digest,archive
p=R/'results/smol_full_expert.json'
full=read(p)
assert 'trained_weights_cpu_vs_npu' in full
state={tr:digest(R/'generated'/f'smol_full_expert_{tr}.pt') for tr in ('cpu','tt')}
ev=[]
for filename in sorted((R/'results').glob('smol_full_expert_roll_*.json')):
    row=read(filename)
    stem=row.get('clip_series',f"smol-full-{row['train']}-{row['eval']}");v=R/'clips'/(stem+'-0.mp4')
    cap=read(v.with_suffix('.json'));assert cap['steps']==row['steps'] and cap['success']==row['success']
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',str(v)]))['streams'][0]
    assert int(stream['nb_read_frames'])==cap['frames'] and stream['width']==stream['height']==256
    timeline={}
    if row['eval']=='tt':
        prog=read(R/'results'/row['progress']);calls=prog['replans']
        assert len(calls)==row['calls'] and all(z['calls']==1161 for z in calls)
        assert calls[0]['exact_original_npu_replan'] and calls[0]['obs_sha256']==row['initial_observation_sha256']
        assert prog['weight_sha256']==full['arms'][row['train']]['weight_sha256']
        work=read(R/f"smol-full-roll-fast-{row['train']}-tt"/'worker.json');assert not work['fallback'] and work['requests']==row['tt_forward_calls']
        timeline=dict(first_policy_seconds=calls[0]['seconds'],median_warm_policy_seconds=statistics.median(x['seconds'] for x in calls[1:]),all_policy_seconds=sum(x['seconds'] for x in calls),first_action_350_cpu_reference_mae=calls[0]['matched_cpu_mae'],bitwise_matched_to_original_graph_on_scene=calls[0]['exact_original_npu_replan'],cache_hits=work['cache_hits'],xla_host_fallback=work['fallback'])
    ev.append(dict(**row,**timeline,clip=str(v.relative_to(R)),clip_sha256=digest(v),camera_frames=cap['frames'],video_bytes=v.stat().st_size))
assert len({row['initial_observation_sha256'] for row in ev})<=1
fixed={f.stem:read(f) for f in (R/'results').glob('smol_full_fixed_*.json')}
rec=dict(**full,full_trained_checkpoint_file_sha256=state,rollouts=ev,fixed=fixed,optimized_fixed={f.stem:read(f) for f in (R/'results').glob('smol_fast_fixed_*.json')},training_worker=read(R/'smol-full/worker.json'),
  scope_note='All 99,880,992 trainable SmolVLA expert parameters enter SGD. Matrix forward, dInput, dWeight for the unfrozen 117 projections run on the enabled NPU. The frozen VLM, attention, norm, gradient accumulation and SGD are host. Separate output-only head 4-way results are listed in smol.json.')
out=R/'artifacts/smol_full.json';out.write_text(json.dumps(rec,indent=2)+'\n')
source=[*(R/'dependencies/smol').glob('*.json'),*[R/'dependencies'/f for f in ['model.py','runtime.py','data.py','tt_backend.py','base_env.sh']],*[R/f for f in ['smol_full_expert.py','smol_full_fixed.py','smol_full_roll.py','smol_full_roll_npu.py','fast_worker.py','smol_full_fast_check.py','tuning/bench.py','tuning/original_worker.py','fixture_sim.py','smol_expert_block.py','smol_matched.py','vector_backend.py','worker.py','sim_eval.py','sim.py','libero_client.py','record.py','run.sh','package_smol_full.py','package.py','README.md','SMOL_FULL.md']]]
archive(R/'artifacts/smol_full_code.zip',source)
data=[out,p,*list((R/'tuning/kernel_proofs').glob('*')),*list((R/'results').glob('smol_fast_fixed_*.json')),*list((R/'generated').glob('smol_full_episode_actions_*.npz')),*list(R.glob('smol-full-roll-fast*/hlo/*mlir')),R/'tuning/bench.json',R/'generated/smol_initial_fixture.npz',*list((R/'results').glob('smol_full_progress_*.json')),*list(R.glob('smol-full-roll-*/worker.json')),R/'provenance.json',R/'smol-full/worker.json',R/'logs/smol_full_expert.log',*list((R/'results').glob('smol_full_fixed_*.json')),*list((R/'generated').glob('smol_full_fixed_*.npz')),*list((R/'results').glob('smol_full_expert_roll_*.json'))]
archive(R/'artifacts/smol_full_evidence.zip',data)
print('validated',len(ev),'episodes and',len(fixed),'fixed runs')
