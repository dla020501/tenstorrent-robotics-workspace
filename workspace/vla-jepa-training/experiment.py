import json
import socket
import selectors
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import ttnn
from PIL import Image
from tt_vla_jepa.api import VLAJEPA, resolve_tokenizer_dir
from tt_vla_jepa.reference.pipeline import VLAJEPAReference
import tt_vla_jepa

sys.path.insert(0, '/workspace/vla-jepa-base-p150/demo/harness')
import wire
from policy_server import file_sha, tree_digest


def camera_pair(images):
    return [np.asarray(Image.fromarray(im).resize((128, 128), Image.Resampling.BOX)
                       .resize((224, 224), Image.Resampling.BILINEAR)) for im in images]


def cache_features(model, root):
    states = torch.load('/workspace/workspace/third_party/LIBERO/libero/libero/init_files/libero_goal/open_the_middle_drawer_of_the_cabinet.pruned_init', weights_only=False)
    xy = [10, 11, 17, 18, 24, 25, 31, 32]
    with h5py.File('/data/libero/libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5') as demo_file:
        data = demo_file['data']
        reserved = np.asarray(states)[:5, xy]
        for ep in range(8, len(data)):
            demo = data[f'demo_{ep}']
            if np.min(np.max(np.abs(reserved - demo['states'][0, :][xy]), axis=1)) < 0.002:
                print('reserved placement', ep, flush=True)
                continue
            path = root / f'demo_{ep:02}.pt'
            if path.exists():
                continue
            actions = torch.from_numpy(demo['actions'][:]).float()
            indices = list(range(ep % 4, len(actions) - 7, 4))
            conds = []
            for i in indices:
                images = camera_pair([demo['obs'][cam][i][::-1, ::-1] for cam in ('agentview_rgb', 'eye_in_hand_rgb')])
                model(images, 'open the middle drawer of the cabinet', seed=0)
                conds.append(ttnn.to_torch(model.model._shared['cond']).reshape(32, 2048).clone())
            torch.save(dict(indices=indices, cond=torch.stack(conds), action=torch.stack([actions[i+1:i+8] for i in indices])), path)
            print('cached', ep, len(indices), flush=True)


def evaluate(model, work, condition):
    stats = json.loads(Path('/workspace/vla-jepa-base-p150/demo/harness/official_libero_action_stats.json').read_text())['action']
    cpu_reference = isinstance(model, VLAJEPAReference)
    uses_state = model.spec.has_state_input
    info = dict(package={'tree_sha256': tree_digest(Path(tt_vla_jepa.__file__).parent)[0], 'version': tt_vla_jepa.__version__},
                harness={'policy_server_sha256': file_sha(Path(__file__))}, model_info={'backend': 'torch-cpu-fp32'} if cpu_reference else model.info,
                weights_directory=str(model.ck.path if cpu_reference and hasattr(model.ck, 'path') else getattr(model,'weights_path','')),
                state_mode='lerobot' if uses_state else 'pretrain_no_state', cameras=['image', 'image2'], num_cameras=2, num_steps=4,
                stats={'action_min': stats['min'], 'action_max': stats['max']}, condition=condition)
    sock_path = work / (condition + '.sock')
    sock_path.unlink(missing_ok=True)
    out = work / condition
    out.mkdir(exist_ok=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.bind(str(sock_path))
        sock.listen()
        with (out / 'rollout.log').open('w') as log:
            proc = subprocess.Popen(['bash', str(work / 'rollout.sh'), str(out), str(sock_path)], stdout=log, stderr=subprocess.STDOUT)
            with selectors.DefaultSelector() as clients:
                clients.register(sock, selectors.EVENT_READ)
                while proc.poll() is None:
                    for key, _ in clients.select(timeout=.5):
                        if key.fileobj is sock:
                            conn, _ = sock.accept()
                            clients.register(conn, selectors.EVENT_READ)
                            continue
                        conn = key.fileobj
                        if not conn.recv(1, socket.MSG_PEEK):
                            clients.unregister(conn)
                            conn.close()
                            continue
                        msg, buf = wire.recv_msg(conn)
                        if msg['type'] == 'info':
                            wire.send_msg(conn, dict(ok=True, info=info))
                            continue
                        start = time.perf_counter()
                        obs = np.frombuffer(buf, dtype=np.uint8).reshape(2, 224, 224, 3)
                        images = camera_pair(obs)
                        if cpu_reference:
                            pred = model(images, msg['instruction'], torch.tensor(msg['state']) if uses_state else None,
                                         VLAJEPA.make_noise(msg['seed']))['actions_norm']
                        else:
                            pred = model(images, msg['instruction'], state=msg['state'] if uses_state else None,
                                         seed=msg['seed']).actions_normalized
                        norm = pred.reshape(7, 7).numpy()
                        act = (norm.clip(-1, 1) + 1) * 0.5 * (np.array(stats['max']) - stats['min']) + stats['min']
                        act[:, 6] = np.where(norm[:, 6] >= .5, -1, 1)
                        ms = (time.perf_counter() - start) * 1000
                        wire.send_msg(conn, dict(ok=True, actions=act.tolist(), actions_normalized=norm.tolist(),
                                                 call_ms=ms, timing_ms={'inference': ms}))
            assert proc.wait(timeout=120) == 0, str(out / 'rollout.log')
    sock_path.unlink()


if __name__ == '__main__':
    work = Path(__file__).parent
    root = Path('/data/s2/minseok/vla-jepa/single-task')
    initial = root.parent / 'VLA-JEPA-Pretrain-e946c3e5'
    torch.set_num_threads(6)
    for condition in ('pretrain', 'cpu', 'npu'):
        if (work / condition / 'summary.json').exists():
            continue
        weights = initial if condition == 'pretrain' else root / condition
        if not (weights / 'model.safetensors').exists():
            break
        with VLAJEPA.from_pretrained(variant='pretrain', weights_dir=str(weights)) as model:
            if condition == 'pretrain':
                cache_features(model, root)
            evaluate(model, work, condition)
