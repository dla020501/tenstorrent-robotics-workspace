"""Rebuild the report and sibling fixture/code bundle from executed results."""
import hashlib,json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile
import numpy as np
root=Path(__file__).resolve().parent
public=root/'public';public.mkdir(exist_ok=True)
def get(name):return json.loads((root/'results'/(name+'.json')).read_text())
def sha_file(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,v):path.write_text(json.dumps(v,indent=2,allow_nan=False))
def record(name,model):
    f=get(name+'-policy');native=get(name+'-native');single=get(name+'-native-singlethread');port=get(name+'-port')
    assert f['matched_initial_weights'] and not port['worker']['fallback']
    assert f['rows']['port']['live_worker_device']['endpoint']['current_link_width']=='8'
    assert not native.get('grad_and_update') and not single.get('grad_and_update')
    line=next(x.split('TT_FATAL: ')[1] for x in (root/'logs'/(name+'-native-singlethread.log')).read_text().splitlines() if 'TT_FATAL: Reader indices' in x)
    return {'model':model,'scope':'Full original policy on CPU; on the skill port the final time-wise 1x1 readout is replaced by FP32 vectorized kernels. Other layers remain CPU. Same unmodified checkpoint for both. Same actual demonstration batches and noise.',
            'weights':f['rows']['original']['initial_sha256'],'training':f,
            'native_head_only':{'shape':[a['x']['shape'] for a in native['inputs']],'forward_max_abs_vs_cpu':[a['vs_author_cpu']['max_abs'] for a in native['forward_npu']],
                                'default_backward_error':native['error'],'single_thread_backward_error':single['error'],'single_thread_driver_error':line},
            'skill_head_only':{'shape':[a['x']['shape'] for a in port['inputs']],'forward_max_abs_vs_cpu':[a['vs_author_cpu']['max_abs'] for a in port['forward_npu']],
                            'dw':port['grad_and_update']['dw']['error'],'db':port['grad_and_update']['db']['error'],'updated_w':port['grad_and_update']['updated_w']['error']},
            'hardware':port['device_after']}
act=get('full');norm=get('norm-native');portnorm=get('norm-port');conv=get('conv-dw-native');convport=get('conv-dw-port')
data={'ACT':{'scope':'First complete ACT training forward on real ALOHA sample and release weights, no SGD update in this full-batch replay. 20 centered norms replaced in skill-port arm. Full ACT uses FP32 tensors; matrix engines may use TF32. Native Conv2d vs ConvPatchGrad dW isolated separately on a captured real batch.','full':act,'f_layer_norm_default_two_calls':norm['npu_runs'],'f_layer_norm_compile_const_eval_false':get('norm-native-const-off')['npu_runs'],'f_layer_norm_skill_port':portnorm['npu_runs'],'native_projection_dW':{"cpu":conv['cpu_original'],"npu_error":conv['npu_runs'][0]['error'],'driver_note':'Reader indices buffer page size 132 exceeds worst-case CB size 64, conv2d_op_program_factory_common.cpp:323'},'skill_projection_dW':convport['npu_runs'][0]},
      'Diffusion Policy':record('diffusion','Diffusion Policy'), 'FlowPolicy':record('flow','FlowPolicy')}
act_orig=root/'results/act-original-rollouts.json'
if act_orig.exists():data['ACT']['new_original_cpu_vs_archived_skill_rollout']=json.loads(act_orig.read_text())
cpp=Path('/opt/venvs/forge/lib/python3.12/site-packages/pjrt_plugin_tt/tt-metal/ttnn/cpp/ttnn/operations/conv/conv2d/conv2d_op_program_factory_common.cpp')
versions=json.loads(Path('/data/s2/minseok/fp32-nov29/kernel-audit/conv/versions.json').read_text())
assert sha_file(cpp)==versions['source_sha256'] and versions['assertion_source_equal']
data['runtime_source']={**versions,'installed_cpp_file_sha256':sha_file(cpp),'public_source_url':'https://github.com/tenstorrent/tt-metal/blob/'+versions['metal']+'/ttnn/cpp/ttnn/operations/conv/conv2d/conv2d_op_program_factory_common.cpp#L312-L323','scope':'Same exact packaged C++ source documented in earlier native survey; current assertion logged anew for all three policies.'}
f=root/'results/flow-original-episodes.json'
if f.exists():data['FlowPolicy']['new_unmodified_cpu_rolls_vs_archived_skill']=json.loads(f.read_text())
r={}
for mode in ['original','port']:
    p=root/'results'/('pusht-roll-'+mode+'.json')
    if p.exists():
        j=json.loads(p.read_text())
        if j['success'] is not None:r[mode]=j
if len(r)==2:
    a,b=r['original'],r['port']
    assert a['init_observation_sha256']==b['init_observation_sha256'] and a['shared_head_sha256']==b['shared_head_sha256']
    aa,bb=(np.array(q['actions']) for q in (a,b));n=min(len(aa),len(bb))
    diff=np.abs(aa[:n]-bb[:n]);mismatch=np.flatnonzero((diff!=0).any(1))
    data['Diffusion Policy']['new_fixed_weight_rollout']={'original_cpu':{k:v for k,v in a.items() if k!='actions'},'skill_npu_head':{k:v for k,v in b.items() if k!='actions'},'overlap_steps':n,'max_action_abs_diff_over_overlap':float(diff.max()),'first_disagree_step_1based':1+int(mismatch[0]) if len(mismatch) else None,'paired_scope':'Same CPU-trained native final layer loaded into each implementation. Seed 42 in PushT; policy seed 31, CPU simulation, every action in raw files.'}
put(public/'native-vs-skill.json',data)
lognames=['conv-dw-native','diffusion-native-singlethread','flow-native-singlethread','flow-native','diffusion-native']
for name in lognames:
    lines=(root/'logs'/(name+'.log')).read_text().splitlines()
    detail=[v for v in lines if 'TT_FATAL: Reader indices' in v or 'conv2d_op_program_factory_common.cpp:323' in v or 'INTERNAL ASSERT FAILED' in v]
    (root/'results'/(name+'-driver.txt')).write_text('\n'.join(detail)+'\n')
with ZipFile(public/'native-vs-skill-replay.zip','w',ZIP_DEFLATED,compresslevel=6) as z:
    files=[p for pat in ['*.py','*.sh','inputs/*.pt','inputs/*.json','results/*.json','results/*.mlir','results/*.txt','diffusion_bridge/*.py','flow_bridge/*.py','tt_smolvla/*.py','results/flow-original-*.npz'] for p in sorted(root.glob(pat)) if (p.suffix!='.json' or not ('pusht-roll' in p.name and json.loads(p.read_text())['success'] is None))]
    files.extend([root/'README.md',public/'native-vs-skill.json'])
    if (public/'paired-movies.json').exists():files.append(public/'paired-movies.json')
    archive_d=Path('/data/s2/minseok/fp32-nov29')
    dependencies={
        'tasks':['diffusion_one.py','diffusion.py','act_full_env.py','act_full_sim.sh','capture_video.py','act_norm.py','act_conv.py','act_full_train.py','act_release.py','act_full_roll.py','act_train_inputs.py','vector_backend.py','worker.py'],
        'policies-c':['flow.py','common.py','flow_simenv.sh','flow_physics.py','flow_roll.py','flow_replay_video.py','capture_video.py','vector_backend.py','worker.py']}
    included={}
    for group,names in dependencies.items():
        for name in names:
            q=archive_d/group/name
            arc='previous-experiment/'+group+'/'+name
            z.write(q,arc);included[arc]=sha_file(q)
    for f in files:z.write(f,f.relative_to(root))
    z.writestr('SHA256.json',json.dumps({**included,**{str(f.relative_to(root)):sha_file(f) for f in files}},indent=2))
with ZipFile(public/'native-vs-skill-replay.zip') as z:assert z.testzip() is None
print([(f.name,sha_file(f),f.stat().st_size) for f in public.glob('*') if f.is_file()])
