"""Build source/data manifests, native rollout video hyperlinks, and paired metrics from machine records."""
import csv,fcntl,hashlib,json,os,subprocess,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
def read(path):return json.loads((root/path).read_text())
def write(path,data):
 target=root/path;tmp=target.with_suffix(target.suffix+'.pending-'+str(os.getpid()))
 tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(target)
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def archive(path,files):
 target=root/path;stage=target.with_suffix('.zip.pending-'+str(os.getpid()))
 with zipfile.ZipFile(stage,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for f in sorted(set(files)):z.write(f,f.relative_to(root))
 with zipfile.ZipFile(stage) as z:assert z.testzip() is None
 stage.replace(target)
 return dict(path=path,sha256=sha(root/path),bytes=(root/path).stat().st_size)
def main():
 from precision_audit import audit
 audit()
 names=('human','divla','dexvla','edge','flow')
 out={};rows=[];modes={};assets=[];npu_check={}
 for n in names:
    train=read(f'records/{n}.json');w='edge-train' if n=='edge' else n
    worker=read(f'{w}-run/worker.json');opt=read(f'{w}-run/optimizer.json')
    assert not worker['fallback'] and not opt['fallback'] and opt['steps']==2
    npu_check[n]=dict(worker=worker,optimizer=opt)
    if n in ('divla','dexvla'):
        path=root/'records'/f'{n}-transfer-roll.json';ep=json.loads(path.read_text()) if path.exists() else []
    elif n=='edge':ep=[read(p.relative_to(root)) for p in sorted((root/'records').glob('edge-roll-*.json'))]
    elif n=='flow':ep=read('records/flow-roll.json')
    else:ep=[]
    if n=='flow' and (root/'records/flow-videos.json').exists():
        improved={(x['train'],x['eval'],x['seed']):x['video'] for x in read('records/flow-videos.json')}
        ep=[dict(x,video=improved.get((x['train'],x['eval'],x['seed']),x['video'])) for x in ep]
    for x in ep:
        seed=x.get('seed',7)
        h=x.get('initial_observation_sha256',x.get('init_qpos_qvel_sha256'))
        p=root/x['video']
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames,r_frame_rate','-of','json',str(p)]))['streams'][0]
        assert info['codec_name']=='h264' and int(info['nb_read_frames'])>0
        assets.append(dict(model=n,path=x['video'],sha256=sha(p),bytes=p.stat().st_size,**info))
        row=dict(model=n,train=x['train'],eval=x['eval'],seed=seed,initial_sha256=h,success=x['success'],env_steps=x.get('steps',x.get('physics_steps')),queries=x.get('calls',x.get('queries',x.get('policy_queries'))),max_reward=x.get('max_reward'),video=x['video'],trajectory=x.get('trajectory',x.get('state_trajectory')))
        assert (root/row['trajectory']).is_file()
        rows.append(row)
    out[n]=dict(training=train,scope=train['scope'],rollouts=ep,device=opt['device'],fallback=worker['fallback'],checkpoint_mode={'human':'full released student','divla':'released Qwen, untrained action UNet and fusion','dexvla':'247 matched stage-1 expert tensors; untrained output head + seeded fusion','edge':'public Qwen and vision base weights, seeded projector; kScale S3 404','flow':'local full-model pretraining 128 CPU minibatches then two new output-layer updates'}[n])
    for seed in sorted(set(r['seed'] for r in rows if r['model']==n)):
        z=[r for r in rows if r['model']==n and r['seed']==seed]
        assert len({r['initial_sha256'] for r in z})==1,n
    modes[n]=dict(arms=len(ep),success=sum(r['success'] for r in ep) if ep else None,task={'human':'original HITR rearrangement, unmeasured','dexvla':'cross-robot ALOHA transfer','divla':'cross-robot ALOHA transfer','edge':'LIBERO Object, exploratory decoder','flow':'Adroit hammer'}[n])
    if n=='human' and (root/'records/human-motion-roll.json').exists():
        modes[n]['separate_object_free_tracking_rollouts']=len(read('records/human-motion-roll.json'))
    if n=='human' and (root/'records/human-public-frames.json').exists():
        out[n]['released_visual_and_language_probe']=read('records/human-public-frames.json')
    if n=='human' and (root/'records/human-real-motion.json').exists():
        out[n]['separate_public_motion_training']=read('records/human-real-motion.json')
        hw=read('human-real-motion-run/worker.json');op=read('human-real-motion-run/optimizer.json');assert not hw['fallback'] and not op['fallback'] and op['steps']==2
        npu_check['human_public_motion']=dict(worker=hw,optimizer=op)
        hroll=root/'records/human-motion-videos.json'
        if hroll.exists():
            measured=read('records/human-motion-videos.json')
            assert len(measured)==8
            for frame in (30,80):
                assert len({r['initial_sha256'] for r in measured if r['heldout_start_frame']==frame})==1
            for row in measured:
                pi=root/row['video']
                info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames,r_frame_rate','-of','json',str(pi)]))['streams'][0]
                assert int(info['nb_read_frames'])==61 and row['sha256']==sha(pi)
                assets.append(dict(model=n,scope='reduced blind native humanoid tracking',path=row['video'],sha256=sha(pi),bytes=pi.stat().st_size,**info))
            out[n]['separate_native_tracking']=measured
            with (root/'human-tracking.csv').open('w') as csvfile:
                fields=['train','eval','heldout_start_frame','steps','initial_sha256','tracking_mae_radians','minimum_pelvis_z','ever_pelvis_below_0_5m','trajectory','video']
                csvout=csv.DictWriter(csvfile,fieldnames=fields);csvout.writeheader()
                for row in measured:
                    csvout.writerow({k:(row['joint_tracking_radians']['mae'] if k=='tracking_mae_radians' else row[k]) for k in fields})
    if n=='flow' and (root/'records/flow-expert-control.json').exists():
        out[n]['harness_control']=read('records/flow-expert-control.json')
    if n in ('divla','dexvla') and (root/'records/aloha-harness-control.json').exists():
        out[n]['harness_control']=read('records/aloha-harness-control.json')
 with (root/'episodes.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=['model','train','eval','seed','initial_sha256','success','env_steps','queries','max_reward','video','trajectory']);wr.writeheader();wr.writerows(rows)
 from paired_drift import run as drift
 write('records/paired-trajectory-fp32.json',drift(rows))
 write('results.json',dict(date='2026-11-29',models=out,scope='FP32 head contractions and SGD on Blackhole, other layers/loss and gradient plumbing on CPU FP32. 2 matched updates; HLO and fallback audited.',precision=npu_check,rollout_summary=modes,unavailable=read('records/blockers.json'),sources='records/provenance.json',by_episode='episodes.csv',videos=assets))
 from publication import build
 write('publication-index.json',build(root,out,rows,assets))
 code=list(root.glob('*.py'))+list(root.glob('*.sh'))+[f for f in (root/'vendor').rglob('*') if f.is_file() and f.suffix in ('.py','.sh')]+[root/'README.md']
 evidence=list((root/'records').glob('*.json'))+[root/'results.json',root/'publication-index.json',root/'episodes.csv',root/'logs/preflight.txt']+list((root/'logs').glob('*.log'))+list(root.glob('*-run/*.json'))+list(root.glob('*-run/*.mlir'))+list(root.glob('*-run/worker.log'))+list((root/'videos').glob('*.npz'))
 evidence+=list(root.glob('human-tracking.csv'))+list((root/'human-motion').glob('native-pd.npz'))
 weights=list((root/'weights').glob('*.pt'))
 publication=read('publication-index.json')
 videos=list(assets)+publication['controls']['FlowPolicy_Adroit']['verified_videos']
 recordings=[root/v['path'] for v in videos]+[root/'episodes.csv',root/'human-tracking.csv',root/'publication-index.json']
 write('downloads.json',{k:archive('five-fp32-'+k+'.zip',files) for k,files in [('source',code),('evidence',evidence),('weights',weights),('rollouts',recordings)]})
if __name__=='__main__':
 with (root/'.assemble.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);main()
