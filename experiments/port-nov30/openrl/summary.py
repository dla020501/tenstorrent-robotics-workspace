from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
def read(name):return json.loads((root/name).read_text())
def file_hash(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def arm_record(name,o):
    return dict(condition=name,success=o['success'],steps=o['steps'],initial_observation_sha256=o['initial_observation_sha256'],video_sha256=o['mp4_sha256'],actions_sha256=hashlib.sha256(json.dumps(o['actions'],separators=(',',':')).encode()).hexdigest(),prefixes=o['prefix_count'],mismatching_post_tokens_on_own_prefixes=o['token_mismatches_on_base_prefixes'])
m=read('extended-metrics.json')
ls=read('long-train.json')
held={}
for name,arms in m['results'].items():
    if not (name.endswith('/tt') or name=='original/none'):continue
    held[name]={g:{k:r[k] for k in ['episodes','tokens','full_vocab_token_CE','delta_CE_from_original','CE_improved_episodes','teacher_forced_top1_correct','teacher_forced_top1_changed','bootstrap_CE_delta_95','heldout_PPO_policy_loss','heldout_GRPO_policy_loss','tokens_certified_unchanged_by_top2_gap','median_max_logit_change','largest_logit_change','smallest_original_top2_gap']} for g,r in arms.items() if g!='train-replay-control'}
out={'status':'held-out complete','tested':'OpenVLA full-vocabulary supervised loss on selected 256 action rows; RL4VLA PPO, VLA-RFT and RLinf-VLA GRPO replay on same backbone. Fixed teacher-forced predictions in two tasks; closed loop from one original configuration.','training':ls['rows'],'heldout':held,'heldout_training_note':'Six demos per task, 2 frames per demo, 7 labeled tokens; tiny added fine-tune train corpus, excluded episodes could overlap original pretraining. Frozen CPU backbone; host full-softmax statistics and offline measures traced separately.','rollout_context':'Independent original policy rollout (seed 7, task/init 0); frozen HF full-backbone CPU and head selection. Old four-arm post measurements use same init. 96-update NPU weights run separately, evaluated on the CPU. Raw per-prefix check specifies actual NPU coverage.'}
if (root/'npu-holdout.json').exists():out['npu_heldout']=read('npu-holdout.json')['results']
if (root/'new-control.json').exists():
    original=read('new-control.json')
    if 'mp4_sha256' in original:
        out['rollout_original']=arm_record('original',original)
        out['prior16_videos_matching_original']=sum(s==original['mp4_sha256'] for s in original['comparison_mp4_sha256'].values())
        prior=json.loads(Path('/data/s2/minseok/fp32-nov29/tasks/strict/rl_roll_both.json').read_text())['rollouts']
        out['matched_prior_initial_states']=sum(arm['initial_observation_sha256']==original['initial_observation_sha256'] for arm in prior)
        out['prior_16_post_rollouts']=prior
if (root/'trained96/new-control.json').exists():
    trained=read('trained96/new-control.json')
    if 'mp4_sha256' in trained:
        out['rollout_96']=arm_record('NPU96_cpu_eval',trained)
        if 'rollout_original' in out:
            assert original['initial_observation_sha256']==trained['initial_observation_sha256']
            def switches(actions):
                return [{'step':i+1,'gripper':x[6]} for i,x in enumerate(actions) if i==0 or actions[i-1][6]!=x[6]]
            aa,bb=original['actions'],trained['actions']
            first=next((i for i,(left,right) in enumerate(zip(aa,bb)) if left!=right),None)
            out['paired_96_control']={'same_initial_state':True,'base_success':original['success'],'post_success':trained['success'],'base_end_steps':original['steps'],'post_end_steps':trained['steps'],'first_different_action_step_1_based':None if first is None else first+1,'base_action_at_first_difference':None if first is None else aa[first],'trained_action_at_first_difference':None if first is None else bb[first],'base_gripper_switches':switches(aa),'trained_gripper_switches':switches(bb)}
for name in ['rollout','rollout96']:
    p='npu-'+name+'.json'
    if (root/p).exists():out['actual_device_'+name]=read(p)['results']
if all(k in out for k in ['rollout_original','rollout_96','actual_device_rollout','actual_device_rollout96','npu_heldout']):out['status']='complete'
out['weight_records']={n:m['weight_records'][n] for n in held}
out['author_entrypoints']={}
for name in ['RL4VLA','VLA-RFT','RLinf-VLA']:
    r=read('strict/author-'+name+'.json')
    out['author_entrypoints'][name]={'error':r.get('stage_error'),'device_registry_result':r.get('recognized')}
(root/'summary.json').write_text(json.dumps(out,indent=2))
