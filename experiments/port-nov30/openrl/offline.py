"""Hold evaluator and frozen backbone fixed while swapping the optimized action rows."""
import hashlib,json,sys
from itertools import product
import numpy as np
from pathlib import Path
import torch
from safetensors import safe_open
root=Path(__file__).resolve().parent
old=Path('/data/s2/minseok/fp32-nov29/tasks/strict')
base=Path('/data/s2/minseok/vla7/downloads/openvla-7b-finetuned-libero-spatial')
torch.set_num_threads(4)
torch.set_float32_matmul_precision('highest')
f=torch.load(root/'heldout-features.pt',weights_only=True)
partial='partial' in sys.argv
if not partial:assert (root/'heldout-split.json').exists()
groups=[v['group'] for v in f['records']]
hs=f['x'];labels=f['target']
keymap=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
key=next(k for k in keymap if k.endswith('lm_head.weight'))
with safe_open(base/keymap[key],framework='pt') as reader:
    full=reader.get_tensor(key).float()
orig=hs@full.T
orig_rows=full[31744:32000].clone()
wsrc=torch.load(old/'features.pt',weights_only=True)['w']
assert torch.equal(orig_rows,wsrc)
del full
orig[...,31744:32000]=-torch.inf
heads={'original/none':orig_rows}
for method in ['OpenVLA','RL4VLA','VLA-RFT','RLinf-VLA']:
    for dev,w in torch.load(old/('rl-'+method+'.pt'),weights_only=True).items():
        heads[method+'/'+dev]=w
extended='extended' in sys.argv
if extended:
    for p in sorted(root.glob('long-*-*.pt')):
        _,device,step=p.stem.split('-')
        heads['OpenVLA-step'+step+'/'+device]=torch.load(p,weights_only=True)
weight_rows={}
evidence={}
raw_rows={}
frame_records={}
for name,weight in heads.items():
    w_delta=weight-orig_rows
    weight_rows[name]={'sha256':hashlib.sha256(weight.numpy().tobytes()).hexdigest(),'changed_values':int((w_delta!=0).sum()),'max_update':w_delta.abs().max().item(),'l2_update':w_delta.double().norm().item()}
    rows=hs@weight.T
    if name=='original/none':reference_rows=rows
    head_abs_change=(rows-reference_rows).abs().amax(-1)
    logits=orig.clone()
    logits[...,31744:32000]=rows
    # A shared FP64 readout of fixed FP32 logits resolves small changes in diagnostic loss.
    dist=logits.double().log_softmax(-1)
    t_logp=dist.gather(-1,labels[...,None]).squeeze(-1)
    action_lp=rows.double().log_softmax(-1).gather(-1,(labels-31744)[...,None]).squeeze(-1)
    token=logits.argmax(-1)
    if name=='original/none':
        top2=logits.topk(2,dim=-1).values
        base_margin=top2[...,0]-top2[...,1]
    raw_rows[name]={'logp':t_logp,'action_logp':action_lp,'token':token}
    frame_records[name]=[dict(greedy_ids=token[i].tolist(),full_vocab_target_logp=t_logp[i].tolist(),action_vocab_target_logp=action_lp[i].tolist()) for i in range(len(groups))]
    evidence[name]={}
    for group in ['train-replay-control','same-task','other-task']:
        idx=[i for i,v in enumerate(groups) if v==group]
        if not idx:continue
        batch=t_logp[idx]
        original=raw_rows['original/none']
        demos=sorted({f['records'][i]['demo'] for i in idx})
        wins=0;flat=0;demo_deltas=[];surrogates=[]
        for demo in demos:
            ii=[i for i in idx if f['records'][i]['demo']==demo]
            value=(original['logp'][ii]-t_logp[ii]).mean().item();wins+=value<0;flat+=value==0;demo_deltas.append(value)
            # Direct 256-action softmax diagnostic independent of full-vocabulary CE.
            assert len(ii)==2 and [f['records'][i]['reward'] for i in ii]==[0.,1.]
            delta=(action_lp[ii]-original['action_logp'][ii])
            surrogates.append((delta[1].mean()-delta[0].mean()).item())
        old_lp=original['action_logp'][idx]
        new_lp=action_lp[idx]
        signs=torch.tensor([f['records'][i]['reward'] for i in idx],dtype=torch.float64).reshape(-1,2)
        advantage=((signs-signs.mean(1,keepdim=True))/(signs.std(1,keepdim=True)+1e-6)).reshape(-1,1)
        # Use the original PPO joint action ratio for RL4VLA; GRPO uses token-wise ratios.
        diff=new_lp-old_lp
        ppo_ratio=diff.sum(1,keepdim=True).exp()
        grpo_ratio=diff.exp()
        ppo=-torch.minimum(ppo_ratio*advantage,ppo_ratio.clamp(.8,1.2)*advantage).mean().item()
        grpo=-torch.minimum(grpo_ratio*advantage,grpo_ratio.clamp(.8,1.2)*advantage).mean().item()
        if len(demo_deltas)==6:
            # All 6**6 ordered within-task bootstrap samples of entire demonstrations.
            resampled=np.asarray(demo_deltas)[np.asarray(list(product(range(6),repeat=6)))].mean(1)
            interval=[float(v) for v in np.quantile(resampled,[.025,.975])]
        else:interval=None
        evidence[name][group]=dict(tokens_certified_unchanged_by_top2_gap=int((base_margin[idx]>2*head_abs_change[idx]).sum()),median_max_logit_change=float(head_abs_change[idx].median()),largest_logit_change=float(head_abs_change[idx].max()),smallest_original_top2_gap=float(base_margin[idx].min()),bootstrap_CE_delta_95=interval,heldout_PPO_policy_loss=ppo,heldout_GRPO_policy_loss=grpo,episodes=len(demos),frames=len(idx),tokens=len(idx)*7,full_vocab_token_CE=-batch.mean().item(),delta_CE_from_original=(original['logp'][idx]-t_logp[idx]).mean().item(),CE_improved_episodes=wins,unchanged_episodes=flat,per_episode_CE_delta=demo_deltas,teacher_forced_top1_correct=int((token[idx]==labels[idx]).sum()),teacher_forced_top1_changed=int((token[idx]!=original['token'][idx]).sum()),reward_conditioned_delta_logp=sum(surrogates)/len(surrogates))
out={'protocol':'Unchanged CPU FP32 evaluator, fixed checkpoint/teacher-forced backbone, original and previously updated action rows. Full-vocabulary log-softmax metrics accumulated in double; RL objective differs from imitation CE. Action-only reward-conditioned contrast = mean delta in expert log probability (reward 1 frame minus reward 0 frame). Distinct held-out episodes for this fine-tune, possible overlap with original pretraining. Teacher-forced top1 is not rollout or return.','groups':groups,'weight_records':weight_rows,'results':evidence}
(root/('preliminary-metrics.json' if partial else 'extended-metrics.json' if extended else 'holdout-metrics.json')).write_text(json.dumps(out,indent=2))
if not partial:
    filename='extended-frame-scores.json' if extended else 'heldout-frame-scores.json'
    (root/filename).write_text(json.dumps(dict(frames=[dict(**r,token_ids=labels[i].tolist()) for i,r in enumerate(f['records'])],heads=frame_records),separators=(',',':')))
print(json.dumps({k:{g:(round(v['full_vocab_token_CE'],8),round(v['delta_CE_from_original'],8),v['CE_improved_episodes'],v['teacher_forced_top1_correct'],v['teacher_forced_top1_changed']) for g,v in r.items()} for k,r in evidence.items() if k.endswith('/tt') or k.startswith('original')},indent=2))
