"""Check the complete 4×4 factorial, independent numerical probes and CPU-only causal control."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).parent.resolve()
subprocess.run([sys.executable,str(root/'summarize.py')],check=True)
summary=json.loads((root/'summary.json').read_text())
assert summary['standard_episode_count']==16 and len(summary['models'])==4 and len(summary['separate_controls'])==1
canonical=json.load(open('/workspace/workspace/outputs/vla7/provenance.json'))
ids={'pi0_torch':('lerobot/pi0_libero_finetuned_v044','project_lerobot'),'oft_torch':('moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10','openvla-oft'),'adapter_torch':('VLA-Adapter/LIBERO-Object-Pro','VLA-Adapter'),'merge_tall':('FYX026/MergeVLA-LIBERO','MergeVLA')}
source_ids={}
for k,(hf,git) in ids.items():
    source_ids[k]=dict(public_checkpoint=canonical['huggingface'][hf],upstream=canonical['git'][git],run_script=k+'.py',source_patch='author-fp32.patch',setup='prepare.py',launch='run.sh',backend='tasks/vector_backend.py',worker='tasks/worker.py',record=['sim_eval.py','sim.py','libero_client.py','record.py'],validation=['summarize.py','compare_rollouts.py','low_bits.py','final_validate.py'])
for name,model in summary['models'].items():
    armset={(arm['train'],arm['eval']) for arm in model['episodes']}
    assert armset=={(a,b) for a in ('cpu','tt') for b in ('cpu','tt')} and len(model['episodes'])==4
    assert model['worker']['fallback']==[] and model['device_matmul_counts_at_end_of_training']['backward_weight']==2
    probe=model['low_bit_probe'];assert probe['first']==2**-20 and probe['exact']==probe['num_values']
    assert len(model['same_weight_and_same_eval_comparisons'])==4
    assert all(set(types)=={'torch.float32'} for types in model['floating_parameters'].values())
    assert all(episode['initial_observation_sha256']=='30dbb463c6a196bc2d6906cef7ed45e12ba5fc46404992713acd33f99c6ac982' for episode in model['episodes'])
control=summary['separate_controls'][0];assert control['steps']==131 and control['success'] and control['full_actions_equal_to_npu'] and control['video_equal_to_npu']
sources=sorted(list(root.glob('*.py'))+list(root.glob('*.sh'))+[root/'author-fp32.patch',Path('/data/s2/minseok/fp32-nov29/tasks/vector_backend.py'),Path('/data/s2/minseok/fp32-nov29/tasks/worker.py')])
source_ids['sha256']={str(k.relative_to(root)) if k.is_relative_to(root) else str(k):hashlib.sha256(k.read_bytes()).hexdigest() for k in sources}
(root/'provenance.json').write_text(json.dumps(source_ids,indent=2))
print('Verified 16 standard episodes and 1 independent CPU intervention')
