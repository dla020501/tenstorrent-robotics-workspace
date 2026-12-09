"""Collect measured arms; require matching training records and initial observations before folding across launches."""
import csv,json,math
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
out=Path('/workspace/workspace/outputs/vla7')
def read(name):
    return json.loads((out/(name+'.json')).read_text())
# model, git repo, primary file, training scope, environment, number of updates, deviation from paper
protocols=[
 ('π₀','openpi','pi0_torch','Gemma expert MLPs (54 projections) + final action projection','LIBERO Object',2,'Frozen PaliGemma; two real demo frames; LeRobot PyTorch checkpoint.'),
 ('OpenVLA','openvla','openvla','256 action-token rows of the 7B language head','LIBERO Spatial',1,'Frozen vision and language backbone; autoregressive whole policy queried each step.'),
 ('OpenVLA-OFT','openvla-oft','oft_torch','All dense layers of the original 7B OFT L1 action head','LIBERO Object',2,'Frozen VLM and proprio projector; official multi-suite 300000 checkpoint, same cached backbone states.'),
 ('HumanVLA','HumanVLA','human','Final actor projection; synthetic 2 x 28 supervised test','Isaac Gym Preview 4',1,'Published student weights. Installed official Isaac Gym Preview 4 and Python 3.8; the binary plugin requires libcuda.so.1 even for a CPU physics probe. Synthetic targets give no behavioral estimate.'),
 ('GR00T N1.5','Isaac-GR00T','groot_residual','Frozen GGUF policy plus a learned 16-step action residual on final denoiser features','LIBERO Object',2,'Original pretraining objective not reproduced. Separately calibrated one scalar and tested it across five initial states.'),
 ('VLA-Adapter','VLA-Adapter','adapter_torch','All dense layers of the published Object-Pro action head','LIBERO Object',2,'Frozen VLM; L1 loss on real demos; attention and LayerNorm on CPU.'),
 ('MergeVLA','MergeVLA','merge_tall','Four experts; task-selected TATallMask; final head projection','LIBERO Object',2,'Object selected before evaluation; no learned dynamic router.'),
 ('Diffusion-VLA','DexVLA','divla','Original U-Net conditioning combiner','Real bimanual robot',2,'Actual HDF5, frozen Qwen2-VL, seeded fusion and untrained U-Net; no matched workcell.'),
 ('DexVLA','DexVLA','dexvla','Final ScaleDP-L expert projection','Real bimanual robot',2,'Published Stage 1 expert, seeded task fusion; no matched workcell.'),
 ('EdgeVLA','EdgeVLA','edge','Qwen2 + DINOv2/SigLIP, final image projector layer','LIBERO Object',2,'Released endpoint 404; seeded projector. Stock predict_action rejected Qwen2TokenizerFast. Exploratory rollout with Qwen placeholder decoder constrained to the action bins used for training.'),
 ('SmolVLA','project_lerobot','smol_matched','All unfrozen action-expert weights; TTNN matmuls and attention','LIBERO Spatial',2,'Same local step-1000 checkpoint; fixed noise, same original policy and data.'),
 ('DreamVLA','DreamVLA','dream','Final DiT projection, author ModelWrapper per-step ensembling','LIBERO Object',2,'LIBERO-Object checkpoint, original frozen encoders. 128px, seed66, 5 settling steps, cap 600. Separate 256px 3-step protocol also recorded.'),
 ('RL4VLA','RL4VLA','rl','PPO actor and value projection on replayed action tokens','Recorded LIBERO observations',1,'Offline teacher-forced 6 sequences from three demonstrations; unmodified online pipeline not reproduced.'),
 ('VLA-RFT','VLA-RFT','rl','GRPO policy loss on replayed action tokens','Recorded LIBERO observations',1,'No learned world-model rollout or online actor loop.'),
 ('RLinf-VLA','RLinf','rl','GRPO actor loss on replayed action tokens','Recorded LIBERO observations',1,'Original Ray worker failed to recognize an accelerator before model load.'),
 ('ACT','ACT','act_trained_seed0','Final action projection, plus independent whole-model TT-XLA tests','ALOHA Transfer Cube',2,'Published LeRobot policy. Primary comparison seed 0; independent seed42 and four pretrained controls.'),
 ('Octo-Small','octo','octo_residual','Frozen GGUF policy plus a learned 4-step action residual on final denoiser features','LIBERO Object',2,'Source reference is JAX/Flax. Also tested a scalar gain on five initial states.'),
 ('Diffusion Policy','diffusion_policy','diffusion','Final action projection of released PushT policy','PushT',2,'LeRobot checkpoint. Identical seed42 and initial image in all four arms, cap300.'),
 ('FlowPolicy','FlowPolicy','flow','All parameters, all Linear matmuls and gradients on TT, conv/optimizer on CPU','Adroit Hammer',2,'Matched random initialization and two AdamW updates. Original MuJoCo 2.1 mj_envs task, point clouds; no full 3000-epoch training.')]
order=[('cpu','cpu'),('cpu','tt'),('tt','cpu'),('tt','tt')]
assert len(protocols)==19
def strict(v):
    if isinstance(v,float) and not math.isfinite(v):return str(v).replace('inf','Infinity')
    if isinstance(v,list):return [strict(a) for a in v]
    if isinstance(v,dict):return {k:strict(a) for k,a in v.items()}
    return v
def merge_arms(base,extras,training_key):
    data=read(base);rows={};sources={}
    for name in [base,*extras]:
        record=read(name)
        for k,val in record[training_key].items(): assert data[training_key][k]==val, name
        for obs in record['rollouts']:
            k=obs['train'],obs['eval']
            if k in rows:
                for f in ('success','steps','initial_observation_sha256'):assert rows[k][f]==obs[f],(name,k,f)
            else:rows[k]=obs;sources[k]=name
    return [dict(**rows[k],file=sources[k]+'.json') for k in order if k in rows]
def arms_for(name,base,data):
    if name=='EdgeVLA':
        assert read('edge_train_replay')['train']==data['train']
        return [dict(**read('edge_roll_'+a+'_'+b),file='edge_roll_'+a+'_'+b+'.json') for a,b in order]
    if name=='DreamVLA':
        assert read('dream_train_replay')['training']==data['training']
        return [dict(**read('dream_retrained_'+a+'_'+b),file='dream_retrained_'+a+'_'+b+'.json') for a,b in order if (out/('dream_retrained_'+a+'_'+b+'.json')).is_file()]
    if name=='OpenVLA':return merge_arms(base,['openvla_tt_cpu','openvla_tt_tt','openvla_retry_cpu_tt'],'training')
    if name=='Diffusion Policy':return merge_arms(base,['diffusion_cpu_tt','diffusion_tt_cpu'],'train')
    return [dict(**v,file=base+'.json') for v in data.get('rollouts',[])]
def measurements(name,d):
    if name in ('RL4VLA','VLA-RFT','RLinf-VLA'):
        return 'postupdate_max_abs_actor_weight_difference',d['methods'][name]['trained_max_parameter_difference']
    if name=='EdgeVLA':return 'action_token_logit_mae',d['logit_mae']
    if name=='SmolVLA':return 'action_mae',d['pretrained_mae']
    record=d.get('same_weights',d)
    if 'mae6' in record:return 'first_6_action_dimensions_mae',record['mae6']
    return ('pixel_action_mae' if name=='Diffusion Policy' else 'action_mae'),record['mae']
def shots(model,base):
    files=['groot','adapter','octo','pi0']
    if base not in files:return None
    original=read(base);extra=read(base+'_extra')
    assert original['gain']==extra['gain']
    pairs={v['eval']:[dict(**v,initial_state=0)] for v in original['rollouts'] if v['train']==v['eval']}
    for v in extra['rollouts']:pairs[v['eval']].append(v)
    for a,b in zip(pairs['cpu'],pairs['tt']):
        assert a['initial_state']==b['initial_state'] and a['initial_observation_sha256']==b['initial_observation_sha256']
    return {k:dict(successes=sum(v['success'] for v in vs),episodes=len(vs),episode_records=vs) for k,vs in pairs.items()}
def native_pi0():
    assert read('pi0_torch')['train']==read('pi0_train_replay')['train']
    result={'same_start_checkpoint':True,'training':'Same 55-layer hybrid updates as primary PyTorch trial, then exported to the patched full-model TTNN implementation. CPU evaluation uses matching Tenstorrent torch reference.', 'groups':{}}
    for train in ('pre','cpu','tt'):
        pair={k:read('pi0_native_'+train+'_'+k) for k in ('cpu','tt')}
        cpu=pair['cpu']['held_out_pred'];tt=pair['tt']['held_out_pred']
        assert len(cpu)==len(tt)==32
        delta=[abs(a-b) for u,v in zip(cpu,tt) for a,b in zip(u[:6],v[:6])]
        assert pair['cpu']['initial_observation_sha256']==pair['tt']['initial_observation_sha256']
        result['groups'][train]=dict(mae6=sum(delta)/len(delta),maxabs6=max(delta),reference_eval={key:{k:v for k,v in row.items() if k not in ('held_out_pred','scope')} for key,row in pair.items()})
    c=result['groups']['cpu']['reference_eval']['cpu']['rollouts'];t=result['groups']['tt']['reference_eval']['tt']['rollouts']
    assert len(c)==len(t)==5
    for a,b in zip(c,t):assert a['initial_state']==b['initial_state'] and a['initial_observation_sha256']==b['initial_observation_sha256']
    return result

def run():
    prov=read('provenance');rows=[];records=[]
    for model,git,base,training,env,updates,limits in protocols:
        d=read(base)
        arms=arms_for(model,base,d)
        h={r.get('initial_observation_sha256',r.get('initial_sha256')) for r in arms}
        assert len(h)<=1 and None not in h
        pair={(r['train'],r['eval']):r for r in arms}
        assert len(pair)==len(arms)
        if model not in ('HumanVLA','Diffusion-VLA','DexVLA','RL4VLA','VLA-RFT','RLinf-VLA'):assert len(pair)==4, (model,len(pair))
        kind,num=measurements(model,d)
        n=d.get('parameters',d.get('trainable_parameters',d.get('n_trainable', d.get('trainable'))))
        if n is None:n={'GR00T N1.5':1,'Octo-Small':1,'DreamVLA':5383,'FlowPolicy':255757787,'RL4VLA':1052673,'RLinf-VLA':1048576,'VLA-RFT':1048576}.get(model)
        assert n is not None,model
        rec=dict(model=model,upstream=prov['git'][git],scope=training,environment=env,updates=updates,trainable_parameters=n,main_file=base+'.json',qualification=limits,fixed_weight_test=dict(metric=kind,value=num) if model not in ('RL4VLA','RLinf-VLA','VLA-RFT') else None,postupdate_difference=num if kind.startswith('postupdate') else None,post_training_rollouts=[pair[k] for k in order if k in pair],primary_training=d.get('train',d.get('training', d.get('methods',{}).get(model,d.get('samples',None)))))
        if model=='HumanVLA':rec['primary_training']={'cpu':d['cpu'],'tt':d['tt']}
        if model in ('π₀','GR00T N1.5','VLA-Adapter','Octo-Small'):
            rec['separate_gguf_scalar_calibration_five_initial_states']=shots(model,{'π₀':'pi0','GR00T N1.5':'groot','VLA-Adapter':'adapter','Octo-Small':'octo'}[model])
        statuses={a+'_train_'+b+'_eval':('success' if pair[a,b]['success'] else 'failed')+' '+str(pair[a,b]['steps']) if (a,b) in pair else 'not measured' for a,b in order}
        rows.append(dict(model=model,environment=env,scope=training,matched_updates=updates,trainable_parameters=n,metric=kind,value=num,**statuses,qualification=limits,source=prov['git'][git]['url'],raw_file=rec['main_file']))
        records.append(rec)
    hw={'pi0_full_model_rollouts':native_pi0(),'pi0_official_fixed_weight_test':read('official_pi0_interleaved'),'pi0_unpatched_error':read('official_pi0')['error'].split('backtrace:')[0],'act_all_model_train':read('act_full_train'),'act_train_after_host_layernorm':read('act_hostln_train'),'act_pretrained_full_xla':read('act_native_default_pretrained'),'act_pretrained_xla_with_host_layernorm':read('act_native_hostln_pretrained'),'wm_three_step_native':json.loads((out.parent/'tt_research_readiness/wm_checked_three.json').read_text())}
    smol_pair=[read('smol_native_'+k) for k in ('cpu','tt')]
    if all('heldout_pred' in r for r in smol_pair):
        a,b=smol_pair;diff=[abs(x-y) for u,v in zip(a['heldout_pred'],b['heldout_pred']) for x,y in zip(u[:6],v[:6])]
        hw['smol_official_port_local_weights']=dict(mae6=sum(diff)/len(diff),maxabs6=max(diff),rollout_records=[{k:v for k,v in r.items() if k!='heldout_pred'} for r in smol_pair])
    stock=read('openvla_stock_pretrained_cpu')
    hw['official_openvla_port']={'original_hf_cpu':stock,'ttnn_variants':{}}
    for variant in ('ropefix','ropefix_fast','tokenfix','tokenfix_fast','qkfix','cachedreset','hfmatched','bf16','dual'):
        fn=out/('official_openvla_'+variant+'.json')
        if not fn.is_file():continue
        record=json.loads(fn.read_text()); clean={k:v for k,v in record.items() if k!='mae6_against_hf_cpu'}
        if 'heldout_action' in clean:
            if 'ids_sha256' in clean:
                for k in ('ids_sha256','pixels_sha256'):assert clean[k]==stock[k]
            delta=[abs(a-b) for a,b in zip(clean['heldout_action'][0][:6],stock['heldout_action'][0][:6])]
            clean['mae6_compared_to_unmodified_hf_cpu']=sum(delta)/6
            clean['maxabs6_compared_to_unmodified_hf_cpu']=max(delta)
            clean['gripper_matches_unmodified_cpu']=clean['heldout_action'][0][-1]==stock['heldout_action'][0][-1]
            if 'heldout_token_ids' in clean:clean['tokens_equal_unmodified_hf_cpu']=sum(a==b for a,b in zip(clean['heldout_token_ids'],stock['heldout_token_ids']))
            if 'success' in clean and 'success' in stock:assert clean['initial_observation_sha256']==stock['initial_observation_sha256']
        hw['official_openvla_port']['ttnn_variants'][variant]=clean
    if (out/'act_relearned_head.json').is_file():hw['act_fresh_head_40_episode_training']=read('act_relearned_head')
    for n in ('act_device_optimizer','act_device_optimizer_verified','act_untrained_extra','act_device_trained_rollout','flow_extended_cpu','flow_extended_tt','flow_extended_rollout'):
        if (out/(n+'.json')).is_file():hw[n]=read(n)
    if 'act_untrained_extra' in hw and 'act_fresh_head_40_episode_training' in hw:
        corpus=hw['act_fresh_head_40_episode_training']['rollouts'];extra=hw['act_untrained_extra']['rollouts']
        for r in extra:
            assert all(r['initial_observation_sha256']==a['initial_observation_sha256'] for a in corpus if a['seed']==r['seed'])
    hw['human_isaac_runtime']=read('human_isaac_probe')
    hw['rl_fixed_weight_logits']=read('rl_same_weights')
    rl_files=[out/('rl_roll_'+ev+'.json') for ev in ('cpu','tt')]
    if all(f.is_file() for f in rl_files):
        assert read('rl_train_replay')==read('rl')
        aux=[row for f in rl_files for row in json.loads(f.read_text())['rollouts']]
        if len(aux)==12:
            assert len({(r['method'],r['train'],r['eval']) for r in aux})==12
            assert len({r['initial_observation_sha256'] for r in aux})==1
            hw['rl_offline_heads_in_libero']=aux
            for rec,table in zip(records,rows):
                if rec['model'] not in ('RL4VLA','VLA-RFT','RLinf-VLA'):continue
                pairs={(r['train'],r['eval']):r for r in aux if r['method']==rec['model']}
                rec['separate_post_offline_update_common_openvla_spatial_evaluation']=[pairs[k] for k in order]
                for tr,ev in order:
                    a=pairs[tr,ev];table['common_openvla_replay_'+tr+'_train_'+ev+'_eval']=('success' if a['success'] else 'failed')+' '+str(a['steps'])
            for tab in rows:
                for tr,ev in order:tab.setdefault('common_openvla_replay_'+tr+'_train_'+ev+'_eval','')

    hw['smol_official_quick_verification']={'reference':'lerobot/smolvla_base','one_step':{'pcc':0.9987,'mae':0.4855,'maxabs':1.4495},'five_steps':{'pcc':0.9880,'mae':0.3980,'maxabs':0.9681},'log':'official_smol_compat2.run','unit':'raw test output'}
    report=dict(additional_hardware_evidence=hw,snapshot='2026-11-24 UTC',hardware=prov['hardware'],criteria='A success is the simulator termination/success condition. A missing episode is not a failure. TT in the main matrix is a hybrid route. Native whole-model tests are separate. Per-model metric units differ. No paper-scale training or suite-wide paper score reproduced.',train_eval_order=order,models=records,secondary_raw=['act_full_train.json','act_hostln_train.json','act_native_default_pretrained.json','act_native_hostln_pretrained.json','act_pretrained.json','act.json','dream.json','dream_official_cpu.json','dream_official_tt.json','merge_pre_expert.json','merge_pre_average.json','merge.json','pi0_gradients.json','oft.json','provenance.json'])
    (out/'study_results.json').write_text(json.dumps(strict(report),indent=2,ensure_ascii=False,allow_nan=False))
    with (out/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print('validated',len(rows),'model rows;',sum(len(r['post_training_rollouts']) for r in records),'primary crossed training/evaluation episodes')
if __name__=='__main__':run()
