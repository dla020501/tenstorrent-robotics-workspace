"""Extract paired native-PhysX observations, archived applied actions and the trained upper actor."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

root=Path(__file__).resolve().parent
prior=Path('/data/s2/minseok/fp32-nov29/upper')
out=root/'data'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    out.mkdir(exist_ok=True)
    manifest={'sources':[], 'cohorts':[], 'training':'TT-XLA FP32 vector PPO and Adam, 256 actual upper-level PhysX transitions, 10 updates after released OpenRL actor checkpoint.'}
    obs=[]; actions=[]
    for seed in (2026,4027):
        cohort=[]; applied=[]
        for slot in range(4):
            f=prior/'native_upper'/f'seed{seed}_xla_resident_xla_vector_{slot}.npz'
            with np.load(f) as trace:
                cohort.append(trace['obs']);applied.append(trace['action'])
            manifest['sources'].append(dict(file=f.name,sha256=sha(f),frames=len(cohort[-1]),slot=slot,seed=seed))
        length=min(80,min(map(len,cohort)))
        obs.append(np.stack([v[:length] for v in cohort],1))
        actions.append(np.stack([v[:length] for v in applied],1))
        manifest['cohorts'].append(dict(seed=seed,frames_per_slot=length))
    np.savez_compressed(out/'replay.npz',obs=np.concatenate(obs),action=np.concatenate(actions))
    f=prior/'native_upper/resident_xla_vector.pt'
    shutil.copyfile(f,out/f.name)
    manifest['weights_file_sha256']=sha(f)
    manifest['replay_file_sha256']=sha(out/'replay.npz')
    manifest['obs_array_sha256']=hashlib.sha256(np.concatenate(obs).tobytes()).hexdigest()
    manifest['action_array_sha256']=hashlib.sha256(np.concatenate(actions).tobytes()).hexdigest()
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
