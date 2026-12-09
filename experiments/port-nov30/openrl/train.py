"""Use verified archived labels and the public checkpoint; rerun one training step on real silicon."""
from pathlib import Path
import hashlib
import json
import os
import torch
import torch_xla
import runpy
import sys
from pcie import check
root=Path(__file__).resolve().parent
old=Path('/data/s2/minseok/fp32-nov29/tasks/strict')
out=root/'strict'
for f in ['features.pt','rl.json','rl-RL4VLA.pt','rl-VLA-RFT.pt','rl-RLinf-VLA.pt']:
    p=out/f
    if not p.exists():p.symlink_to(old/f)
stage=sys.argv[1]
source={'supervised':'open_update.py','replay':'rl_resident.py'}[stage]
def md(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert md(root/source)==md(old.parent/source)
torch_xla.device()
start=check()
runpy.run_path(str(root/source),run_name='__main__')
report={'script':source,'sha256':md(root/source),'device_before':start,'device_after':check(),'training_fixture_sha256':md(old/'features.pt')}
if stage=='supervised':
    new=torch.load(out/'rl-OpenVLA.pt',weights_only=True);prev=torch.load(old/'rl-OpenVLA.pt',weights_only=True)
    report['weights_match_original_run_bitwise']={k:torch.equal(w,prev[k]) for k,w in new.items()}
    report['results']=json.loads((out/'open_update.json').read_text())
else:
    report['results']=json.loads((out/'rl_resident.json').read_text())
(root/('training-'+stage+'.json')).write_text(json.dumps(report,indent=2))
