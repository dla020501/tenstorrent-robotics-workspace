"""Package the current completed analysis plus reproducible per-frame scores."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json,hashlib
root=Path(__file__).resolve().parent
old=Path('/data/s2/minseok/fp32-nov29/tasks')
artifacts=['provenance.json','source-checks.json','cpu-scheduling.json','training-supervised.json','training-replay.json','long-train.json','heldout-split.json','holdout-metrics.json','extended-metrics.json','heldout-frame-scores.json','extended-frame-scores.json','npu-holdout.json','new-control.json','trained96/new-control.json','npu-rollout.json','npu-rollout96.json','summary.json']
sources=['README.md','heldout_features.py','offline.py','rollout.py','rollout96.py','longer.py','train.py','npu_compare.py','open_update.py','worker.py','rl_resident.py','pcie.py','author_probe.py','provenance.py','recheck.py','run_heldout.sh','run_roll.sh','run_roll96.sh','run_device.sh','run_longer.sh','run_npu.sh','analyze_heldout.sh','run_authors.sh','package.py','summary.py','analyze_rollouts.sh']
files={name:root/name for name in sources+artifacts if (root/name).exists()}
for name in ['rl_roll_both.json','rl.json','rl_resident.json','open_update.json','author-RL4VLA.json','author-RLinf-VLA.json','author-VLA-RFT.json']:
    p=(root/'strict'/name) if name.startswith('author-') else (old/'strict'/name)
    files['prior/'+name if not name.startswith('author-') else name]=p
for name in ['rl_features.py','rl_fp.py','vector_backend.py','rl_run.sh','rl_device.py','rl_sim.py','libero_client.py','capture_video.py','rl_eval.py']:
    files['previous-scripts/'+name]=old/name
with ZipFile(root/'openrl-code-evidence.zip','w',compression=ZIP_DEFLATED,compresslevel=9) as z:
    for name,p in files.items():z.write(p,name)
    z.writestr('SHA256.json',json.dumps({n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in files.items()},indent=2))
with ZipFile(root/'openrl-code-evidence.zip') as z:assert not z.testzip()
print(len(files), (root/'openrl-code-evidence.zip').stat().st_size)
