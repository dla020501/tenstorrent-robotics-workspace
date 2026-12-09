"""Pinned real robot samples and original RVQ CPU reference, with zero NPUs.

The dataset training contract supplies a zero state. These samples do not
contain measured proprioception and cannot qualify the inference state path.
Images/instructions are retained for subsequent native Qwen conditioning.
"""
import hashlib
import io
import json
import tarfile
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_model
from models.normalizer.normalizer import LinearNormalizer
from vqvae.models.multivqvae import MultiVQVAE


def main():
    torch.set_num_threads(4)
    assets = json.loads(Path('outputs/tenstorrent/real_assets.json').read_text())
    assert assets['complete']
    paths = {}
    for source in assets['sources']:
        for item in source['files']:
            path = Path(item['path'])
            assert path.stat().st_size == item['bytes']
            with path.open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == item['sha256']
            paths[source['directory'] + '/' + item['file']] = path
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        parameters = torch.load(paths['rvq/umi_normalizer_wo_downsample_indentity_rot.pt'],
                                weights_only=True, map_location='cpu')
    normalizer = LinearNormalizer()
    normalizer.params_dict = parameters
    normalizer.requires_grad_(False)
    instructions = json.loads(paths['bimanual_ur5e/instructions.json'].read_text())
    records = []
    with tarfile.open(paths['bimanual_ur5e/shards/shard-31-000001.tar']) as archive:
        names = sorted(member.name.removesuffix('.action.npy') for member in archive.getmembers()
                       if member.isfile() and member.name.endswith('.action.npy'))
        for key in [names[0], names[len(names)//2], names[-1]]:
            raw_action = np.load(io.BytesIO(archive.extractfile(key + '.action.npy').read()), allow_pickle=False)
            token = np.load(io.BytesIO(archive.extractfile(key + '.action_token.npy').read()), allow_pickle=False)
            meta = json.load(archive.extractfile(key + '.meta.json'))
            image_bytes = archive.extractfile(key + '.image.jpg').read()
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            assert raw_action.dtype == np.float32 and raw_action.shape == (24, 20)
            assert token.shape == (27,) and np.issubdtype(token.dtype, np.integer)
            assert token.min() >= 0 and token.max() < 1024 and image.size == (768, 384)
            action = torch.from_numpy(raw_action).unsqueeze(0)
            normalized = normalizer['action'].normalize(action)
            torch.testing.assert_close(normalizer['action'].unnormalize(normalized), action, atol=2e-7, rtol=1e-6)
            instruction = instructions[meta['sub_task_instruction_key']]
            assert isinstance(instruction, str) and instruction
            records.append({'key': key, 'instruction': instruction, 'meta': meta,
                            'image': torch.from_numpy(np.asarray(image).copy()), 'image_jpeg': image_bytes,
                            'actions_raw': action, 'actions': normalized,
                            'state': torch.zeros(1, 1, 20), 'dataset_tokens': torch.from_numpy(token.astype(np.int64)).unsqueeze(0)})
    cfg = json.loads(paths['rvq/config.json'].read_text())
    tokenizer = MultiVQVAE(**cfg).eval().requires_grad_(False)
    load_model(tokenizer, str(paths['rvq/model.safetensors']), strict=True, device='cpu')
    report = {'preprocessing_passed': False, 'rvq_reference_computed': False,
              'native_qualified': False, 'npu_executions': 0, 'torch_version': torch.__version__,
              'scope': 'Real sample preprocessing and original CPU RVQ; native Qwen/RVQ remain unqualified',
              'sources': [{k: source[k] for k in ['repo_id', 'revision']} for source in assets['sources']],
              'rvq_parameters': sum(p.numel() for p in tokenizer.parameters()),
              'state_contract': 'zero state from rdt/dataset.py collate_fn, not measured proprioception', 'samples': []}
    with torch.no_grad():
        for record in records:
            encoded = tokenizer.encode(record['actions'])
            decoded = tokenizer.decode(encoded)
            dataset_decoded = tokenizer.decode(record['dataset_tokens'])
            assert encoded.shape == (1, 27) and decoded.shape == dataset_decoded.shape == (1, 24, 20)
            assert encoded.min() >= 0 and encoded.max() < 1024
            assert torch.isfinite(decoded).all() and torch.isfinite(dataset_decoded).all()
            record.update(rvq_encoded=encoded, rvq_decoded=decoded, dataset_tokens_decoded=dataset_decoded)
            losses = tokenizer.calculate_loss(record['actions'], decoded)
            report['samples'].append({'key': record['key'], 'instruction': record['instruction'],
                'encoded_ids_equal_dataset': bool(torch.equal(encoded, record['dataset_tokens'])),
                'matching_ids': int((encoded == record['dataset_tokens']).sum()),
                'raw_vector_rmse': ((decoded-record['actions']).square().mean().sqrt()).item(),
                'upstream_reconstruction_losses': {name: value.item() for name, value in losses.items()},
                'rotation_metric': 'upstream geodesic loss after 6D Gram-Schmidt; raw vector scale is unconstrained'})
    output = Path('outputs/tenstorrent/real_fixture')
    output.mkdir(exist_ok=True)
    torch.save({'samples': records, 'action_scale': parameters['action']['scale'].detach(),
                'action_offset': parameters['action']['offset'].detach(), 'sources': report['sources']}, output / 'evidence.pt')
    report['evidence_sha256'] = hashlib.sha256((output / 'evidence.pt').read_bytes()).hexdigest()
    report['preprocessing_passed'] = report['rvq_reference_computed'] = True
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
