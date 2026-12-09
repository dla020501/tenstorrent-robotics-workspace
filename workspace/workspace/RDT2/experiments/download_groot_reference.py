"""Fetch and hash the exact public checkpoint used by the GR00T p150 port."""
import concurrent.futures
import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path


def fetch_shard(item, root, snapshot, revision):
    filename = item['rfilename']
    target = snapshot / filename
    size, sha = item['lfs']['size'], item['lfs']['sha256']
    if target.exists():
        assert target.stat().st_size == size
        assert hashlib.file_digest(target.open('rb'), 'sha256').hexdigest() == sha
        return {'file': filename, 'bytes': size, 'sha256': sha}
    partial = target.with_suffix('.partial')
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(
        f'https://huggingface.co/nvidia/GR00T-N1.5-3B/resolve/{revision}/{filename}',
        headers={'Range': f'bytes={offset}-'} if offset else {})
    digest = hashlib.sha256()
    if offset:
        with partial.open('rb') as stream:
            while block := stream.read(8 << 20):
                digest.update(block)
    last = time.monotonic()
    with urllib.request.urlopen(request, timeout=90) as source, partial.open('ab') as output:
        assert source.status == (206 if offset else 200)
        while block := source.read(8 << 20):
            output.write(block)
            digest.update(block)
            offset += len(block)
            if time.monotonic() - last > 20:
                print(json.dumps({'file': filename, 'downloaded': offset, 'total': size}), flush=True)
                last = time.monotonic()
    assert offset == size and digest.hexdigest() == sha
    partial.rename(target)
    return {'file': filename, 'bytes': size, 'sha256': sha}


def main():
    root = Path('/data/s2/minseok/rdt2-assets/reference/changh95/groot_comparison_20261117')
    meta = json.loads((root / 'upstream_metadata.json').read_text())
    revision = meta['sha']
    snapshot = root / 'hf/hub/models--nvidia--GR00T-N1.5-3B/snapshots' / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in ['config.json', 'model.safetensors.index.json', 'experiment_cfg/metadata.json', 'LICENSE']:
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if (root / name).exists():
            shutil.copyfile(root / name, target)
        else:
            target.write_bytes(urllib.request.urlopen(
                f'https://huggingface.co/nvidia/GR00T-N1.5-3B/resolve/{revision}/{name}', timeout=60).read())
    items = [item for item in meta['siblings'] if item['rfilename'].endswith('.safetensors')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch_shard, item, root, snapshot, revision) for item in items]
        results = [future.result() for future in futures]
    report = {'repo': meta['id'], 'revision': revision, 'snapshot': str(snapshot), 'verified_shards': results}
    (root / 'weights_verified.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
