"""Default NativeFMPolicy after GELU repair: recorded-action checks and scene53.

No runtime backend class replacement. Same CPU250 weights and saved CPU noise.
This is a repeated development scene, not a new independent final test.
"""
import os
os.environ['TT_VISIBLE_DEVICES']='5';os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal';os.environ.pop('TT_METAL_WATCHER',None)
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
import torch
import ttnn
import ttml
from PIL import Image
from tenstorrent.fm_policy import NativeFMPolicy
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/qwen_repair_20261112'
    path=root/'production_rollout.json';assert not path.exists()
    prior=json.loads((root/'repaired_rollouts.json').read_text());assert prior['completed'] and prior['episodes'][0]['stable_success']
    audit=json.loads((root/'production_gelu_vjp.json').read_text());assert audit['passed']
    weights=Path(prior['weights']);assert hashlib.file_digest(weights.open('rb'),'sha256').hexdigest()==prior['weights_sha256']
    noise_path=assets/'evidence/native_cpu_weights_20261108/cpu_noise_bank.pt';bank=torch.load(noise_path,weights_only=True)
    directory=Path(prior['episodes'][0]['video']).parent
    sources=[Path(__file__),Path('tenstorrent/fm_policy.py'),Path('tenstorrent/vision_fp32.py'),Path('tenstorrent/ttml_qwen_vision.py'),Path('tenstorrent/ttml_qwen_language.py'),Path('experiments/rdt2_sim/paper_camera_worker.py'),Path('experiments/rdt2_sim/worker.py'),Path('experiments/rdt2_sim/bridge.py')]
    report={'completed':False,'scope':__doc__,'stage':'opening PCI5','weights':str(weights),'weights_sha256':prior['weights_sha256'],
        'new_training_updates':0,'runtime_backend_replacements':0,'recorded_action_checks':[],'episodes':[],
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in sources}}
    path.write_text(json.dumps(report,indent=2)+'\n')
    assert not device_handles();ctx=ttml.autograd.AutoContext.get_instance();ctx.open_device([1,1],[0]);assert device_handles()==[5];device=ctx.get_device()
    policy=NativeFMPolicy(device,weights=torch.load(weights,weights_only=True,mmap=True))
    for query in [0,6,11]:
        image=Image.open(directory/f'observation_{query:03d}.jpg').convert('RGB')
        output=policy.predict(image,'Lift the pot with both hands.',torch.zeros(20),bank['53'][query])
        actions=ttnn.to_torch(output['actions']).reshape(24,20).float();expected=torch.from_numpy(np.load(directory/f'action_{query:03d}.npz')['actions'])
        row={'query':query,'bitwise_equal_to_successful_experimental_policy':torch.equal(actions,expected),'max_abs':float((actions-expected).abs().max())}
        report['recorded_action_checks'].append(row);path.write_text(json.dumps(report,indent=2)+'\n')
        assert row['bitwise_equal_to_successful_experimental_policy'],row
        ctx.reset_graph()
    with (root/'production_rollout_physics.log').open('w') as log:
        process=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.paper_camera_worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        process.stdin.write(json.dumps({'command':'reset','seed':53,'label':'qwen_production_repaired_cpu250'})+'\n');process.stdin.flush();obs=json.loads(process.stdout.readline());query=0
        assert obs['metrics']['initial_state_qpos']==prior['episodes'][0]['initial_state_qpos']
        assert hashlib.file_digest(Path(obs['image']).open('rb'),'sha256').hexdigest()==hashlib.file_digest((directory/'observation_000.jpg').open('rb'),'sha256').hexdigest()
        while not obs['done']:
            output=policy.predict(Image.open(obs['image']).convert('RGB'),obs['instruction'],torch.zeros(20),bank['53'][query])
            actions=ttnn.to_torch(output['actions']).reshape(24,20);assert torch.isfinite(actions).all()
            process.stdin.write(json.dumps({'command':'chunk','actions':actions.tolist()})+'\n');process.stdin.flush();obs=json.loads(process.stdout.readline());query+=1;ctx.reset_graph()
            report['stage']=f'production seed53 frame{obs["steps"]}/600';path.write_text(json.dumps(report,indent=2)+'\n');print(report['stage'],flush=True)
        report['episodes'].append(dict(obs['metrics'],video=str(Path(obs['image']).parent/'rollout.mp4')))
        process.stdin.write(json.dumps({'command':'close'})+'\n');process.stdin.flush();process.stdin.close();assert process.wait()==0
    assert all(hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()==digest for p,digest in report['source_sha256'].items())
    ctx.reset_graph();ttml.close_device_mesh();report.update(completed=True,all_declared_sources_unchanged=True,stage='default production NativeFMPolicy verification complete')
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['episodes'],indent=2))


if __name__=='__main__':main()
