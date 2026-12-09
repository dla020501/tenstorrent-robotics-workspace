from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import json,torch
root=Path(__file__).resolve().parent
def read(p):return json.loads((root/p).read_text())
def getsha(p):return sha256(p.read_bytes()).hexdigest()
def pick(row,keys):return {k:row[k] for k in keys if k in row}
out={'schema':'CPU, same PyTorch stock TT-XLA, guided NPU. Floating inputs and parameters FP32; stock compiler internals are not guaranteed IEEE FP32.','hardware':read('OpenVLA-stock.json')['device'],'models':{},'additional_controls':{'stock_RL_reference':read('native-reference.json'),'fixed_logits':read('logsoftmax-control.json')}}
for m in ['OpenVLA','RL4VLA','VLA-RFT','RLinf-VLA','MAPush','decPLM']:
 a=read(m+'-cpu.json');b=read(m+'-stock.json')
 assert a['input_sha256']==b['input_sha256'] and a['weights_sha256']==b['weights_sha256']
 if m in ['decPLM','MAPush']:
  g=read(m+'-guided.json')
  assert g['weights_sha256']==b['weights_sha256'] and g['input_sha256']==a['input_sha256']
  train={arm:read(m+'-ppo-'+arm+'.json') for arm in ['cpu','stock','guided']}
  assert len({v['batch_sha256'] for v in train.values()})==1
  assert len({v['initial_sha'] for v in train.values()})==1
  out['models'][m]=dict(scope='One full actor/critic PPO + restored Adam on identical recorded PhysX batch, plus separate released actor inference on 32 observations. Simulator and paper-scale training not run in this comparison.',fit=train,actor={arm:pick(v,['status','direct_script','input_sha256','weights_sha256','finite','total','mae','max_abs','fallback_ops','device','device_after']) for arm,v in [('cpu',a),('stock',b),('guided',g)]})
 else:
  restore=('supervised' if m=='OpenVLA' else 'replay')
  rec=read('training-'+restore+'.json')
  if m=='OpenVLA':
   g=rec['results']['rows']['tt'];ww=torch.load(root/'strict/rl-OpenVLA.pt',weights_only=True)['tt'];cw=torch.load(root/'OpenVLA-reference.pt',weights_only=True);g['max_weight_error_vs_fresh_native_cpu']=(ww-cw).abs().max().item()
  else:
   g=rec['results']['methods'][m]['tt']
   prior=torch.load(root/('strict/rl-'+m+'.pt'),weights_only=True)['cpu'];fresh=torch.load(root/(m+'-reference.pt'),weights_only=True)
   g['cpu_reference_max_difference_vs_fresh_cpu']=(prior-fresh).abs().max().item()
  g.update(status='executed',device=rec['device_before'],device_after=rec['device_after'],fallback_ops=rec['results'].get('fallback_ops',rec['results'].get('fallback',[])))
  labels=lambda v:torch.tensor(v['tokens_before'])
  out['models'][m]=dict(scope=a['scope'],shape=a['shape'],weights_sha256=b['weights_sha256'],input_sha256=b['input_sha256'],initial_greedy_diff=int((labels(a)!=labels(b)).sum()),initial_greedy_decisions=labels(a).numel(),fit={'cpu':a,'stock':b,'guided':g})
for model,row in out['models'].items():
 for arm in ['stock','guided']:
  q=row['fit'][arm]; hw=q.get('device',q.get('device_before'))
  assert hw['actual_node']=='/dev/tenstorrent/21' and hw['endpoint']['current_link_width']=='8'
out['origins']=json.loads(Path('/data/s2/minseok/port-nov30/openrl/provenance.json').read_text())
whole=Path('/data/s2/minseok/fp32-nov29/openvla')
host=Path('/workspace/workspace/outputs/vla-web/dist')
for fn in ['native_attempt.json','cpu_fp32.json','embedding_fallback.json']:
 dest='prior-openvla-'+fn
 (root/dest).write_bytes((whole/fn).read_bytes())
videos=json.loads((host/'data/videos.json').read_text())
linked=[v for v in videos if v['id'] in ('openrl-openvla-hf','openrl-openvla-native')]
assert len(linked)==2 and linked[0]['initial_hash']==linked[1]['initial_hash']
(root/'prior-openvla-episodes.json').write_text(json.dumps(linked,indent=2,ensure_ascii=False))
out['models']['OpenVLA']['whole_entry']={'requested_benchmark':'Unmodified HF predict_action on all 7,541,237,184 release parameters promoted to float32 and same input. Actual replay runs with both outer contexts.', 'cpu_inference_mode':read('whole-openvla-cpu.json'),'stock_inference_mode':read('whole-openvla-stock.json'),'cpu_no_grad':read('whole-openvla-cpu-no-grad.json'),'stock_no_grad':read('whole-openvla-stock-no-grad.json'),'full_FP32_TTNN_port':read('prior-openvla-native_attempt.json'),'prior_closed_loop':linked,'prior_closed_loop_scope':'Published spatial checkpoint and same init; CPU BF16 HF and customized TTNN, not identical source/dtype. Public atlas /models/openvla uses these reference videos.'}
for k in ['cpu_inference_mode','stock_inference_mode','cpu_no_grad','stock_no_grad']:
 assert out['models']['OpenVLA']['whole_entry'][k]['status']!='running'
for m in ['RL4VLA','VLA-RFT','RLinf-VLA']:
 out['models'][m]['whole_entry']=read('strict/author-'+m+'.json')
 out['models'][m]['whole_entry']['scope']='Fresh attempt at the otherwise original policy construction (RL4VLA), world-model worker import (VLA-RFT), or accelerator enumeration (RLinf-VLA). No device kernel instrumented before entry; same host missing upstream dependencies.'
for m in ['MAPush','decPLM']:
 out['models'][m]['whole_entry']={'actor_result':'see original export and traced-source control in the actor section', 'physics':'The original simulator is not on the NPU. Fresh PPO test replays one recorded PhysX batch and a restored Adam optimizer; the older closed-loop suite uses the same CPU simulator across the compared policies.', 'coverage':'Author upper actor and critic loaded for MAPush; checkpoint-compatible portable actor/critic verified against author for decPLM. Full paper-scale multi-environment training not rerun in this test.'}
out['additional_controls']['fixed_logits_separate_operators']=read('logsoftmax-split.json')
out['additional_controls']['gather_fixture_independent_roundtrip']=read('gather-roundtrip.json')
out['skills']={'review':'Tenstorrent tt-review-core + tt-model-bringup-review. Checked the actual device descriptor and both PCIe links. Hold CPU reference/data fixed, count fallbacks, report head vs full author trainer.','guided':'Rerun skill-reviewed FP32 pairwise projection/reductions, with high fidelity and FP32 destination accumulation, on identical data.'}
(root/'comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False))
files=[q for q in root.iterdir() if q.is_file() and q.suffix in {'.py','.sh','.json','.md'}]
files+=list((root/'strict').glob('*.mlir'))+list((root/'strict').glob('*.json'))
files=[f for f in files if not f.is_symlink()]
with ZipFile(root/'evidence.zip','w',compression=ZIP_DEFLATED,compresslevel=7) as z:
 for q in sorted(files):z.write(q,q.relative_to(root))
 z.write(root/'selected-token-fixture.npz','selected-token-fixture.npz')
 for log in sorted((root/'logs').glob('whole-open*.log')):z.write(log,log.relative_to(root))
 for q in [Path('/data/s2/minseok/fp32-nov29/upper/vector_ops.py'),Path('/data/s2/minseok/fp32-nov29/upper/train_vector.py'),Path('/data/s2/minseok/fp32-nov29/upper/upper_checkpoint.py')]:z.write(q,'original/upper/'+q.name)
 for name in ['backend','policy','paths','train','training_init','npu_math']:
  q=Path('/data/s2/minseok/fp32-nov29/decplm/implementation/decplm_mujoco')/(name+'.py')
  z.write(q,'original/decplm_mujoco/'+q.name)
with ZipFile(root/'evidence.zip') as z:assert z.testzip() is None
print('verified',len(out['models']),getsha(root/'comparison.json'),getsha(root/'evidence.zip'))
