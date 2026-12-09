"""Validate per-episode matched hashes, simulator success and encoded stream lengths, then produce site downloads."""
import json,hashlib,zipfile,subprocess,argparse
from pathlib import Path
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
scopes={
 'groot':'GR00T N1.5 LIBERO Object. Frozen published BF16 GGUF; host vla.cpp plus the released action projection FP32 on selected backend. A new FP32 98,400-parameter residual head predicting arm (6D) corrections is trained, original gripper unchanged.',
 'octo':'Octo Small 1.5 LIBERO. Published F32 GGUF on host plus original diffusion projection FP32 on selected backend. A new FP32 6,168-parameter residual head is trained on the arm (6D); original gripper unchanged.',
 'dream':'DreamVLA LIBERO Object released weights, pretrained frozen CLIP/MAE vision and native ModelWrapper temporal ensemble. Original FP32 DiT final projection fine-tuned; frozen pipeline includes CPU BF16 vision. Two real updates, separate host optimizer.',
 'smol':'SmolVLA LeRobot F32 step-1000 checkpoint. Original 23,072-parameter action_out_proj trained with native flow-matching objective. All other policy layers and SGD optimizer remain on CPU. No full-expert training is claimed.'}
order=[('cpu','cpu'),('tt','tt'),('cpu','tt'),('tt','cpu')]
def archive(p,files):
    with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(set(files)): z.write(f,str(f.relative_to(R)))
def package(name):
    stems=dict(groot='groot_residual',octo='octo_residual',smol='smol_matched',dream='dream_train_replay')
    base=R/'results'/(stems[name]+'.json');res=read(base)
    if name=='dream':rows=[read(R/'results'/f'dream_retrained_{tr}_{ev}.json') for tr,ev in order]
    else:rows=res['rollouts']
    assert len(rows)==4 and len({r['initial_observation_sha256'] for r in rows})==1
    videos=[]
    for i,row in enumerate(rows):
        tr,ev=row.get('train'),row.get('eval');assert (tr,ev)==order[i]
        stem=f'dream-{tr}-{ev}-0' if name=='dream' else f'{name}-{i}'
        vid=R/'clips'/f'{stem}.mp4';metadata=read(vid.with_suffix('.json'))
        assert metadata['success']==row['success'] and metadata['steps']==row['steps']
        frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','csv=p=0',vid],text=True))
        assert metadata['frames']==frames and frames>=1+row['steps']//2
        thumbnails=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(vid),'-vf','scale=32:32','-pix_fmt','rgb24','-threads','1','-f','rawvideo','-'])
        tile=32*32*3;assert len(thumbnails)==frames*tile
        distinct=len({thumbnails[j:j+tile] for j in range(0,len(thumbnails),tile)})
        assert distinct>1
        videos.append(dict(unique_thumbnail_frames=distinct,train=tr,evaluate=ev,success=row['success'],steps=row['steps'],calls=row['calls'],seconds=row['seconds'],initial_sha256=row['initial_observation_sha256'],clip=str(vid.relative_to(R)),frames=frames,sha256=digest(vid),bytes=vid.stat().st_size))
    worker=read(R/name/'worker.json');assert not worker['fallback'] and all(v['dot']==0 for v in worker['shapes'].values())
    checks=read(R/'checkpoint_measure.json')[name]
    assert checks['all_finite'] and checks['npu_vs_initial']['changed_elements']>0
    projections=R/'results'/f'{name}_projection_parity.json'
    counts=res.get('counts',res.get('tt_counts'))
    item=dict(model=name,scope=scopes[name],chip=worker['chip'],optimizer='two SGD steps; host update and bias gradient, NPU SFPU FP32 projection forward/weight gradient',npu_full_model=False,
        loss=res.get('training',res.get('train')),fixed_input_same_checkpoint=res['same_checkpoint_actions'],frozen_baseline_action_mae=res.get('mae6',res.get('pretrained_mae')),training_and_fixed_counters=counts,checkpoint_checks=checks,
        pretrained=read(R/'provenance.json')[name],weight_sha256={m:digest(R/'generated'/f'{name}_{m}.pt') for m in ['cpu','tt']},worker=worker,rollouts=videos,
        clips_note='Actual LIBERO simulator RGB sensor, every second physics step plus final; one matched initial state per model.',
        fp32_scope='Only contractions routed to worker.py are SFPU FP32. CPU F.linear is the host control. All metric subtraction and means use FP32. Scoped HLO assertions reject lower precision, dot, custom calls and generic reductions. Hardware inputs/outputs are uploaded/downloaded per projection; the hosted SGD is not device-resident.')
    if name in ('groot','octo'):
        item['objective_precision']={'residual_loss':'FP64 residual, square and mean after automatic promotion by raw LIBERO HDF5 action FP64 targets','head_weights_and_aggregate_gradients':'FP32','SGD':'FP32 host','fixed_final_action_mae':'FP32','corrected_same_demo_record':name+'_fp32loss.json'}
        item['fp32_scope']='Original archive. The selected projection contractions, head gradients, SGD parameters and final-action difference metrics are FP32. The training and validation regression loss (residual, square and mean) uses FP64 because the raw HDF5 action labels were float64. The all-FP32 objective was rerun independently in fp32loss/.'
        assert projections.exists();item['isolated_projection']=read(projections)
        item['same_reduction_full_denoising_loop']=read(R/'results'/f'{name}_loop_parity.json')
    if name=='smol' and (R/'results/smol_expert_layer.json').exists():item['additional_expert_probe']=read(R/'results/smol_expert_layer.json')
    if name=='smol' and (R/'results/smol_expert_block.json').exists():
        extra=read(R/'results/smol_expert_block.json')
        if 'trained_weights_cpu_vs_npu' in extra:item['additional_expert_block_training']=extra
    if name=='dream':item['eval_worker']=read(R/'dream-eval/worker.json')
    out=R/'artifacts'/f'{name}.json';out.write_text(json.dumps(item,indent=2,allow_nan=False)+'\n')
    code=[R/k for k in ['vector_backend.py','worker.py','run.sh','record.py','sim.py','libero_client.py','sim_eval.py','package.py','checkpoint_measure.py','provenance.py','README.md']]
    if name in ('groot','octo'):code += [R/'residual_policy.py',R/'capture_projection.py',R/'compare_projection.py',R/'loop_parity.py',R/'dependencies/ggml-port.patch',R/'dependencies/hook.h']
    elif name=='dream':code += [R/'dream_save.py',R/'dream_evals.py',R/'dream_retrained.py',R/'sim_dream.py',R/'sim_eval_dream.py']
    else:code += [R/'smol_matched.py',R/'smol_expert_layer.py',R/'smol_expert_compare.py',R/'smol_expert_block.py',*[R/'dependencies'/f for f in ['data.py','model.py','runtime.py']]]
    code.extend([R/'dependencies/base_env.sh',R/'dependencies/tt_backend.py'])
    archive(R/'artifacts'/f'{name}_code.zip',code)
    evidence=[out,base,R/'provenance.json',R/'checkpoint_measure.json',R/name/'worker.json',R/name/'worker.log',R/'logs'/f'{name}.log',R/'generated'/f'{name}_cpu.pt',R/'generated'/f'{name}_tt.pt',*[R/'clips'/Path(v['clip']).with_suffix('.json').name for v in videos]]
    if name in ('groot','octo'):
        evidence += [projections,R/'results'/f'{name}_loop_parity.json',R/(name+'-loop')/'worker.json',R/'generated'/f'{name}_real_inputs.pt',R/'logs'/f'{name}-capture.log',R/'logs'/f'{name}-resumesim.log',R/(name+'-parity')/'worker.json']
    if name=='smol' and (R/'results/smol_expert_layer.json').exists():evidence += [R/'results/smol_expert_layer.json',R/'smol-expert/worker.json',R/'generated/smol_expert_layer_inputs.pt']
    if name=='smol' and 'additional_expert_block_training' in item:evidence += [R/'results/smol_expert_block.json',R/'smol-block/worker.json',R/'logs/smol_expert_block.log']
    if name=='dream':evidence += list((R/'results').glob('dream_retrained*.json'))+list((R/'logs').glob('dream-*-*.log'))+[R/'dream-eval/worker.json']
    archive(R/'artifacts'/f'{name}_evidence.zip',evidence)
    print(name,[(r['train'],r['evaluate'],r['success'],r['steps']) for r in videos],flush=True)
    return item
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='*',default=list(scopes));a=p.parse_args()
    result={k:package(k) for k in a.names}
    if len(result)==4:(R/'manifest.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
