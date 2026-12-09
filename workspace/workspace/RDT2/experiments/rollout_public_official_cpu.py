"""Matched, closed-loop FP32 CPU control for the four public-checkpoint P150 recordings."""
import functools
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from unittest.mock import patch

import numpy as np
import torch
import transformers
import yaml
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def main():
    repo = Path(__file__).resolve().parents[1]
    assets = Path('/data/s2/minseok/rdt2-assets')
    npu = assets/'evidence/changh95_p150_20261124/public_multitask_obmivgpq'
    reference = json.loads((npu/'report.json').read_text())
    run = Path(tempfile.mkdtemp(prefix='official_cpu_multitask_', dir=npu.parent))
    print(run, flush=True)
    ref_commit = '0797b4c65e588e088d41602685e00dc2bc95852f'
    upstream = run/'upstream'
    with subprocess.Popen(['git','archive',ref_commit,'models','data/umi/common',
                           'configs/rdt/post_train.yaml'],cwd=repo,stdout=subprocess.PIPE) as git:
        with tarfile.open(fileobj=git.stdout,mode='r|') as archive:
            archive.extractall(upstream,filter='data')
        assert git.wait()==0
    sys.path.insert(0,str(upstream))
    sys.path.append(str(repo.parent/'.venv/lib/python3.12/site-packages'))  # OpenCV for the upstream import
    from models.rdt_inferencer import RDTInferencer
    from models.rdt_runner import RDTRunner
    from models.normalizer import LinearNormalizer

    torch.set_num_threads(24)
    torch.set_float32_matmul_precision('highest')
    assert torch.__version__=='2.7.1+cpu' and transformers.__version__=='4.51.3'
    # Load CPU SDPA and pinned local assets; use upstream step() for all predictions.
    fm = RDTInferencer.__new__(RDTInferencer)
    fm.config = yaml.safe_load((upstream/'configs/rdt/post_train.yaml').read_text())
    fm.camera_names = fm.config['dataset']['camera_names']
    fm.use_jpeg = fm.config['dataset']['use_jpeg']
    fm.dtype, fm.device, fm.vision_encoder, fm.lang_embeds_cache = torch.float32,'cpu',None,{}
    fm.processor = AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
    fm.vision_language_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',
        torch_dtype=fm.dtype,attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False)
    ckpt = Path(reference['checkpoint'])
    with (ckpt/'pytorch_model.bin').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==reference['expert_sha256']
    cfg=json.loads((ckpt/'config.json').read_text())
    fm.policy = RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {k:cfg[k] for k in ('act_adaptor','state_adaptor','rdt','noise_scheduler')},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=fm.dtype)
    fm.policy.load_state_dict(torch.load(ckpt/'pytorch_model.bin',map_location='cpu',weights_only=True,mmap=True))
    fm.policy.eval().requires_grad_(False)
    fm.normalizer = LinearNormalizer.load(str(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt'))
    state=np.zeros(20,np.float32)
    samples=npu.parent/'port/code/tt_rdt2/samples'
    sample=np.load(samples/'ur5e_bimanual_example_0.npz')
    original=json.loads((samples/'ur5e_bimanual_example_0.reference.json').read_text())
    torch.manual_seed(0)
    predicted=fm.step(dict(images={k:sample[k] for k in fm.camera_names},state=state),str(sample['instruction']))
    golden_max=float(abs(predicted.numpy()-np.array(original['actions'])).max())
    print('golden max absolute difference',golden_max,flush=True)
    assert golden_max<1e-4
    report=dict(reference,device='cpu',episodes={},source_commit=ref_commit,pytorch=torch.__version__,
                transformers=transformers.__version__,precision='float32',attention='CPU SDPA',
                npu_run=str(npu),golden_max_abs=golden_max,first_chunk={},seed=reference['seed'])
    # Generate the exact noises using the same interpreter and RNG expression as the NPU run.
    subprocess.run([str(repo/'.venv-train/bin/python'),'-c',
        'import numpy as np,torch,sys;seed=int(sys.argv[2]);np.save(sys.argv[1],torch.stack(['
        'torch.randn((1,24,20),generator=torch.Generator().manual_seed(20261118+seed*1000+q))'
        '.bfloat16().float() for q in range(25)]).numpy())',str(run/'noise.npy'),str(report['seed'])],check=True)
    noises=torch.from_numpy(np.load(run/'noise.npy'))
    for task,instruction in report['instructions'].items():
        with (run/f'{task}.log').open('w') as log,subprocess.Popen(
                [str(repo.parent/'.venv/bin/python'),'-u','-m','experiments.rdt2_sim.multitask_video_worker'],
                cwd=repo,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True) as sim:
            request=dict(task=task,seed=report['seed'],folder=str(run/task))
            query=0
            while True:
                sim.stdin.write(json.dumps(request)+'\n')
                sim.stdin.flush()
                line=sim.stdout.readline()
                if not line:
                    raise RuntimeError((run/f'{task}.log').read_text()[-2000:])
                obs=json.loads(line)
                if 'image' not in obs:
                    break
                image=Path(obs['image'])
                if query==0:
                    assert image.read_bytes()==(npu/task/'obs_00.jpg').read_bytes()
                with Image.open(image) as f:
                    rgb=np.asarray(f.convert('RGB'))
                cameras=dict(zip(fm.camera_names,(rgb[:,:384],rgb[:,384:]),strict=True))
                # step() samples noise internally. Supply only the saved starting noise.
                predict=functools.partial(fm.policy.predict_action,noisy_action=noises[query])
                with patch.object(fm.policy,'predict_action',predict):
                    actions=fm.step(dict(images=cameras,state=state),instruction).numpy()
                assert actions.shape==(24,20) and np.isfinite(actions).all()
                if query==0:
                    diff=actions.astype(np.float64)-np.load(npu/task/'action_00.npy')
                    pos=diff[:,[0,1,2,10,11,12]].reshape(24,2,3)*1000
                    grip=diff[:,[9,19]]*1000
                    report['first_chunk'][task]=dict(initial_image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                        mean_xyz_distance_mm=float(np.linalg.norm(pos,axis=2).mean()),
                        max_xyz_distance_mm=float(np.linalg.norm(pos,axis=2).max()),
                        mean_abs_gripper_mm=float(np.abs(grip).mean()))
                request=dict(actions=actions.tolist())
                query+=1
                if query%5==0: print(task,query,flush=True)
            assert sim.wait()==0 and query==obs['queries']==25
            report['episodes'][task]=obs
            (run/'report.json').write_text(json.dumps(report,indent=2))
            print(task,obs,flush=True)


if __name__=='__main__':
    main()
