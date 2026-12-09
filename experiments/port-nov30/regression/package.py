"""Write independent evidence records and the actual sources used for these runs."""
from pathlib import Path
from statistics import mean
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import json
D=Path(__file__).parent
def read(name):return json.loads((D/'records'/(name+'.json')).read_text())
summary={}
for model in ('divla','dexvla','edge'):
    src=read(model+'-independent');measures=[k for k in src['heldout']['tt'][0] if k not in ('episode','demo','start','frame')]
    fixed={'split':src.get('train_demos',src.get('train_episode')),'windows':len(src['heldout']['tt']),'steps':src['steps'],'learning_rate':src['learning_rate'],'metrics':{},'fit':{},'weights_changed':{}}
    for k in measures:
        vals={arm:[r[k] for r in windows] for arm,windows in src['heldout'].items()}
        fixed['metrics'][k]={arm:mean(numbers) for arm,numbers in vals.items()}
        fixed['metrics'][k]['npu_lower_count']=sum(a<b for a,b in zip(vals['tt'],vals['initial']))
    for arm in ('cpu','tt'):
        a=src['changed'][arm];fixed['fit'][arm]={'before':mean(a['before'][:2]),'after':mean(a['after'][:2])}
        fixed['weights_changed'][arm]=a['changed']
    if model=='edge':
        roll=[read('edge-roll-'+arm+'-cpu') for arm in ('initial','tt')]
    else:
        roll=read(model+'-transfer-roll')
    key='initial_observation_sha256' if model=='edge' else 'init_qpos_qvel_sha256'
    assert len(roll)==2 and roll[0][key]==roll[1][key] and roll[0]['checkpoint_sha256']==src['initial_sha256']
    from torch import load
    def digest_weights(ck):
        h=sha256()
        for k,v in load(ck,weights_only=True).items():h.update(k.encode());h.update(v.detach().contiguous().numpy().tobytes())
        return h.hexdigest()
    for arm in ('tt','cpu'):
        new=digest_weights(D/'weights'/(model+'-'+arm+'.pt'));old=digest_weights(Path('/data/s2/minseok/fp32-nov29/policies-c/weights')/(model+'-'+arm+'.pt'))
        assert new==old
        fixed.setdefault('weight_digests',{})[arm]=new
    assert roll[1]['checkpoint_sha256']==fixed['weight_digests']['tt']
    fixed['rollouts']=roll;fixed['device']=json.loads((D/('runtime-'+model)/'active-device.json').read_text())
    summary[model]=fixed
h=read('human-real-motion');rs=read('human-motion-roll')
human={'train':h['loss_history'] if 'loss_history'in h else h['training'],'offline':{arm:[h['training'][arm][key]['mae'] for key in ('heldout_before','heldout_after')] for arm in ('cpu','tt')},'closed_loop':{},'training_clip':'OMOMO 011','heldout_clip':'OMOMO 013','frames':h['n_test_examples'],'device':json.loads((D/'runtime-human/active-device.json').read_text())}
for a in ('initial','cpu','tt'):
    arm=[r for r in rs if r['train']==a]
    assert len(arm)==5
    for i,r in enumerate(arm):
        matches=[v for v in rs if v['heldout_start_frame']==r['heldout_start_frame']]
        assert len({v['initial_sha256'] for v in matches})==1
    human['closed_loop'][a]={'starts':[r['heldout_start_frame'] for r in arm],'joint_mae':mean(r['joint_tracking_radians']['mae'] for r in arm),'mean_min_pelvis_height_m':mean(r['minimum_pelvis_z'] for r in arm)}
summary['humanvla']=human
(D/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
with ZipFile(D/'source-and-evidence.zip','w',compression=ZIP_DEFLATED,compresslevel=8) as z:
    for f in sorted(D.glob('*.py'))+sorted(D.glob('*.sh'))+sorted((D/'records').glob('*.json')):z.write(f,f.relative_to(D))
    for f in (D/'vendor/tt_smolvla').glob('*.py'):z.write(f,f.relative_to(D))
    for arm in ('human','divla','dexvla','edge'):
        for f in sorted((D/('runtime-'+arm)).glob('*.json'))+sorted((D/('runtime-'+arm)).glob('*.mlir')):z.write(f,f.relative_to(D))
    z.write(D/'summary.json','summary.json')
print('verified',[(k,len(v.get('rollouts',[]))) for k,v in summary.items()])
