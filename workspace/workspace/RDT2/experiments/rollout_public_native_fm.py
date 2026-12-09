"""Run the local TTNN FM policy closed-loop, and replay the official CPU observations on chip."""
import hashlib
import json
import os
import multiprocessing
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def predict(policy, image_path, instruction, noise):
    with Image.open(image_path) as image:
        frame = np.asarray(image.convert('RGB'))
    observations = dict(images={'left_stereo': frame[:, :384], 'right_stereo': frame[:, 384:]},
                        state=np.zeros(20, np.float32))
    action = policy.step(observations, instruction, noise=noise).numpy()
    assert action.shape == (24, 20) and np.isfinite(action).all()
    return action


def run_episode(cpu, out, task, chip):
    repo = Path(__file__).resolve().parents[1]
    assets = Path('/data/s2/minseok/rdt2-assets')
    reference = json.loads((cpu/'report.json').read_text())
    assert reference['source_commit'] == '0797b4c65e588e088d41602685e00dc2bc95852f'
    assert reference['precision'] == 'float32' and reference['local_finetune_steps'] == 0
    noises = torch.from_numpy(np.load(cpu/'noise.npy'))
    assert tuple(noises.shape) == (25, 1, 24, 20)
    pci = sorted((entry.resolve().parent.parent.name, int(entry.name.split('!')[-1]))
                 for entry in Path('/sys/class/tenstorrent').glob('tenstorrent!*'))
    os.environ['TT_VISIBLE_DEVICES'] = str(next(i for i, (_, number) in enumerate(pci) if number == chip))
    sdk = Path('/workspace/state/rdt2/metal-runtime-36dc937')
    os.environ['TT_METAL_RUNTIME_ROOT'] = str(sdk)
    sys.path.insert(0, str(sdk/'tt-train/sources/ttml'))
    import ttml
    from tenstorrent.fm_policy import NativeFMPolicy

    torch.set_num_threads(4)
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.open_device([1, 1], [0])
    try:
        handles = {os.path.realpath(fd) for fd in Path('/proc/self/fd').iterdir()}
        assert {path for path in handles if path.startswith('/dev/tenstorrent/')} == {f'/dev/tenstorrent/{chip}'}
        policy = NativeFMPolicy(ctx.get_device(), fm_prefix=True)
        expert = Path(reference['checkpoint'])/'pytorch_model.bin'
        assert policy.asset_sha256[str(expert)] == reference['expert_sha256']
        assert json.loads((expert.parent/'config.json').read_text()) == policy.config
        manifests = [json.loads((assets/name).read_text()) for name in ('vlm_sources.json', 'sources.json')]
        pinned = {row['path']: row['sha256'] for manifest in manifests for src in manifest['sources']
                  for row in src['files']}
        for path, digest in policy.asset_sha256.items():
            if Path(path).is_relative_to(assets):
                assert pinned[path] == digest, path
        with torch.serialization.safe_globals([torch.nn.ParameterDict]):
            norm = torch.load(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',
                              weights_only=True, map_location='cpu')['action']
        scale = norm['scale'].detach().double().numpy().reshape(20)
        offset = norm['offset'].detach().double().numpy().reshape(20)
        report = dict(cpu_run=str(cpu), cpu_commit=reference['source_commit'], cpu_golden_max_abs=reference['golden_max_abs'],
                      expert_revision=reference['expert_revision'], vlm_revision=reference['vlm_revision'],
                      assets_sha256=policy.asset_sha256, local_finetune_steps=0,
                      device_arch=str(ctx.get_device().arch()), selected_layers=policy.config['selected_layers'],
                      precision='FP32 vision and language activations, HiFi4 projections, FP32 FM expert',
                      resident_parameter_tensors=len(policy.conditioner.parameters), seed=reference['seed'],
                      noise_sha256=hashlib.sha256((cpu/'noise.npy').read_bytes()).hexdigest(),
                      gates=dict(relative_l2=0.03, normalized_atol=0.04, normalized_rtol=0.04),
                      episodes={}, completed=False)
        print('Verified checkpoint and loaded native policy', flush=True)
        instruction = reference['instructions'][task]
        rows = []
        with (out/f'{task}.log').open('w') as log, subprocess.Popen(
                [str(repo.parent/'.venv/bin/python'), '-u', '-m', 'experiments.rdt2_sim.multitask_video_worker'],
                cwd=repo, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as sim:
            request = dict(task=task, seed=reference['seed'], folder=str(out/task))
            while True:
                sim.stdin.write(json.dumps(request)+'\n')
                sim.stdin.flush()
                line = sim.stdout.readline()
                if not line:
                    raise RuntimeError((out/f'{task}.log').read_text()[-4000:])
                obs = json.loads(line)
                if 'image' not in obs:
                    break
                query = len(rows)
                assert torch.equal(noises[query], torch.randn((1, 24, 20), generator=torch.Generator()
                                   .manual_seed(20261118 + reference['seed']*1000 + query)).bfloat16().float())
                live = Path(obs['image'])
                cpu_image = cpu/task/f'obs_{query:02}.jpg'
                same = live.read_bytes() == cpu_image.read_bytes()
                assert query or same
                action = predict(policy, live, instruction, noises[query])
                ctx.reset_graph()
                matched = action
                if not same:
                    matched = predict(policy, cpu_image, instruction, noises[query])
                    ctx.reset_graph()
                np.save(out/task/f'replay_action_{query:02}.npy', matched)
                expected = np.load(cpu/task/f'action_{query:02}.npy').astype(np.float64)
                assert expected.shape == (24, 20) and np.isfinite(expected).all()
                diff = matched - expected
                error = diff*scale
                target = expected*scale + offset
                relative = float(np.linalg.norm(error)/max(np.linalg.norm(target), 1e-30))
                xyz = np.linalg.norm(diff[:, [0, 1, 2, 10, 11, 12]].reshape(24, 2, 3), axis=-1)*1000
                grip = np.abs(diff[:, [9, 19]])*1000
                rows.append(dict(query=query, same_closed_loop_image=same, relative_l2=relative,
                                 cpu_image_sha256=hashlib.sha256(cpu_image.read_bytes()).hexdigest(),
                                 normalized_max_abs=float(np.abs(error).max()), mean_xyz_mm=float(xyz.mean()),
                                 max_xyz_mm=float(xyz.max()), mean_gripper_mm=float(grip.mean()),
                                 passed=bool(relative <= 0.03 and np.all(np.abs(error) <= .04+.04*np.abs(target)))))
                request = dict(actions=action.tolist())
                if (query+1)%5 == 0:
                    print(task, query+1, 'matched relative L2', relative, flush=True)
            assert sim.wait() == 0 and len(rows) == obs['queries'] == 25 and obs['steps'] == 600
        report['episodes'][task] = dict(npu=obs, cpu=reference['episodes'][task], paired_replay=rows, device=f'/dev/tenstorrent/{chip}')
        (out/task/'comparison.json').write_text(json.dumps(report['episodes'][task], indent=2)+'\n')
        return report
    finally:
        ctx.reset_graph()
        ttml.close_device_mesh()


def main(cpu=None):
    # Each policy fits on a single chip. The four independent worlds can run concurrently.
    if cpu is None:
        cpu = Path('/data/s2/minseok/rdt2-assets/evidence/changh95_p150_20261124/official_cpu_multitask_6nroy_w3')
    runs = Path(__file__).resolve().parents[1]/'outputs/tenstorrent/public_fm_rollout'
    runs.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=runs, prefix='run_'))
    print(out, flush=True)
    jobs = [(cpu, out, task, chip) for task, chip in [('lift', 5), ('pour', 13), ('stack', 21), ('fold', 29)]]
    with multiprocessing.get_context('spawn').Pool(len(jobs)) as pool:
        reports = pool.starmap(run_episode, jobs)
    episodes = {}
    for worker in reports:
        episodes.update(worker.pop('episodes'))
    report = reports[0]
    assert all(worker == report for worker in reports)
    report.update(episodes=episodes, completed=True,
                  numerical_pass=all(row['passed'] for e in episodes.values() for row in e['paired_replay']))
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    assert report['numerical_pass'], out/'report.json'


if __name__ == '__main__':
    main()
