"""Build the four-model FP32 reproducibility summary; keep the CPU-only causal control separate."""
from pathlib import Path
import hashlib
import json
import subprocess

r=Path(__file__).parent.resolve()
manifest=json.loads((r/'manifest.json').read_text())
comparisons=json.loads((r/'comparison.json').read_text())
result={'scope':'Two supervised SGD updates using a final projection; full frozen backbone and optimizer on CPU FP32. NPU evaluation and training use the actual final projection and its weight gradient on a Blackhole chip. No claim of end-to-end device execution.',
        'protocol':'LIBERO Object, task 0, initial state 0, seed 7, 10 warm-up steps, maximum 280 physics steps; one episode per arm.',
        'models':{},'standard_episode_count':len(manifest)}
for tag,model in [('pi0_torch','π0'),('oft_torch','OpenVLA-OFT'),('adapter_torch','VLA-Adapter'),('merge_tall','MergeVLA')]:
    p=r/'results'/(tag+'.json')
    if not p.exists():continue
    j=json.loads(p.read_text())
    runs=[m for m in manifest if m['model']==model]
    encoded=[dict(train=m['train'],eval=m['eval'],success=m['success'],steps=m['steps'],initial_observation_sha256=m['initial_observation_sha256'],video=m['video'],trace=m['action_trace']) for m in runs]
    row=dict(learning_rate=1e-4 if tag=='merge_tall' else 1e-5,SGD_updates=2,entry=str(r/(tag+'.py')),
        trainable=j.get('parameters',j.get('n_trainable')),floating_parameters=j.get('float_parameter_elements'),
        raw_result=str(p),fixed_input_mae6=j.get('mae6'),fixed_input_max6=j.get('maxabs6'),updated_weight_max_abs=j.get('max_weight_difference'),
        loss=j.get('training',j.get('train')),device_matmul_counts_at_end_of_training=j.get('counts'),
        episodes=encoded,same_weight_and_same_eval_comparisons=[c for c in comparisons if c['model']==model])
    worker=r/(tag+'-run')/'worker.json'
    if worker.is_file():row['worker']=json.loads(worker.read_text())
    low=r/(tag+'-precision')/'low_bits.json'
    if low.is_file():row['low_bit_probe']=json.loads(low.read_text())
    result['models'][model]=row
control=r/'adapter_tree_control.json'
if control.is_file():
    c=json.loads(control.read_text());v=Path(c['rollout']['video'])
    assert hashlib.sha256(v.read_bytes()).hexdigest()==c['rollout']['sha256']
    frames=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(v)]))
    assert frames==c['rollout']['frames']
    result['separate_controls']=[dict(model='VLA-Adapter',result=str(control),entry=str(r/'adapter_tree_control.py'),video=str(v),success=c['rollout']['success'],steps=c['rollout']['steps'],first=c['first'],full_actions_equal_to_npu=c['vs_standard_cpu_train_npu_eval']['all_applied_actions_bitwise_equal'],video_equal_to_npu=c['equal_video_sha_to_npu'])]
tmp=r/'summary.tmp';tmp.write_text(json.dumps(result,indent=2));tmp.replace(r/'summary.json')
