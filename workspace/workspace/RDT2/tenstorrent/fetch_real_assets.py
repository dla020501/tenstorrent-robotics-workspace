"""Pinned public RDT2 validation assets on the separate data filesystem.

Acquires one real-data shard for loader/qualification preparation. Acquisition
alone does not qualify dataset coverage, real conditioning, or robot quality.
"""
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars


def main():
    disable_progress_bars()
    root = Path('/data/s2/minseok/rdt2-assets')
    root.mkdir(parents=True, exist_ok=True)
    sources = [
        {'repo_id': 'robotics-diffusion-transformer/RVQActionTokenizer', 'repo_type': 'model',
         'revision': 'a6a614ae049cc3b9fa6bd4f5fadaeee3375d4dec', 'directory': 'rvq',
         'files': [('config.json', 401), ('LICENSE', 11365),
                   ('umi_normalizer_wo_downsample_indentity_rot.pt', 28194), ('model.safetensors', 1745474512)]},
        {'repo_id': 'robotics-diffusion-transformer/BimanualUR5eExample', 'repo_type': 'dataset',
         'revision': '5550bc13fc38348360626a030dc585c8d2d5298f', 'directory': 'bimanual_ur5e',
         'files': [('README.md', 5179), ('LICENSE', 11365), ('instructions.json', 156902),
                   ('shards/shard-31-000001.tar', 238120960)]},
    ]
    report = {'scope': 'pinned asset acquisition only; model qualification remains open',
              'complete': False, 'sources': []}
    destination = Path('outputs/tenstorrent/real_assets.json')
    for source in sources:
        record = {key: value for key, value in source.items() if key != 'files'}
        record['files'] = []
        report['sources'].append(record)
        for filename, expected_bytes in source['files']:
            path = Path(hf_hub_download(repo_id=source['repo_id'], repo_type=source['repo_type'],
                revision=source['revision'], filename=filename, token=False,
                local_dir=root / source['directory'], cache_dir=root / 'cache'))
            assert path.stat().st_size == expected_bytes, (str(path), path.stat().st_size, expected_bytes)
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                while block := stream.read(8 * 1024 * 1024):
                    digest.update(block)
            record['files'].append({'file': filename, 'path': str(path), 'bytes': expected_bytes, 'sha256': digest.hexdigest()})
            destination.write_text(json.dumps(report, indent=2) + '\n')
            print('verified', source['repo_id'], filename, expected_bytes, flush=True)
    report['complete'] = True
    destination.write_text(json.dumps(report, indent=2) + '\n')
    (root / 'sources.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
