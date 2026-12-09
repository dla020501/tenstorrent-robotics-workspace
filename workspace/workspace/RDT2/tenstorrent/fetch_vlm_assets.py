"""Acquire the actual RDT2-VQ conditioning weights and pinned processors.

Uses the separate data filesystem. Base Qwen contributes processor files only;
its language/vision weights are not substituted for the RDT2-VQ checkpoint.
"""
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import disable_progress_bars


def main():
    disable_progress_bars()
    root = Path('/data/s2/minseok/rdt2-assets')
    sources = [
        ('Qwen/Qwen2.5-VL-7B-Instruct', 'cc594898137f460bfe9f0759e9844b3ce807cfb5', 'qwen_processor', False),
        ('robotics-diffusion-transformer/RDT2-VQ', 'ec7e7f3aa4259224481c3cbd5816cc3f35354bec', 'rdt2_vq', True),
    ]
    report = {'complete': False, 'scope': 'Pinned acquisition; no native conditioning qualification', 'sources': []}
    destination = Path('outputs/tenstorrent/vlm_assets.json')
    api = HfApi(token=False)
    for repo, revision, directory, weights in sources:
        info = api.model_info(repo, revision=revision, files_metadata=True)
        assert info.sha == revision
        record = {'repo_id': repo, 'revision': revision, 'directory': directory, 'files': []}
        report['sources'].append(record)
        files = [item for item in info.siblings if item.rfilename.endswith(('.json', '.txt', '.jinja'))
                 or (weights and item.rfilename.endswith('.safetensors'))]
        files.sort(key=lambda item: (item.rfilename.endswith('.safetensors'), item.rfilename))
        for item in files:
            # Base weights' index is not a processor dependency.
            if not weights and item.rfilename == 'model.safetensors.index.json':
                continue
            path = Path(hf_hub_download(repo, item.rfilename, revision=revision, token=False,
                                        local_dir=root / directory, cache_dir=root / 'cache'))
            assert path.stat().st_size == item.size
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            record['files'].append({'file': item.rfilename, 'path': str(path), 'bytes': item.size, 'sha256': digest})
            destination.write_text(json.dumps(report, indent=2) + '\n')
            print('verified', repo, item.rfilename, item.size, flush=True)
    report['complete'] = True
    destination.write_text(json.dumps(report, indent=2) + '\n')
    (root / 'vlm_sources.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
