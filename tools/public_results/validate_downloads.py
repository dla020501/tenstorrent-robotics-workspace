import hashlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np
import zstandard
from huggingface_hub import HfApi, hf_hub_download
from safetensors.numpy import load_file
from safetensors.torch import load as load_torch

W = Path(os.environ.get("RESULTS_WORKDIR", Path(__file__).resolve().parent))
repo = "dla020501/tenstorrent-robotics-experiment-results"
api = HfApi(token=False)
target = W / "anon-tests"
target.mkdir(exist_ok=True)
c = sqlite3.connect("file:" + str(W / "results.sqlite") + "?mode=ro", uri=True)
rev = api.dataset_info(repo, revision=os.environ.get("RESULTS_REVISION")).sha


def get(p, r):
    return Path(hf_hub_download(repo, p, repo_type="dataset", revision=r, token=False))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


script = get("read_result.py", rev)
assert sha(script) == sha(W / "data/read_result.py")
spec = importlib.util.spec_from_file_location("publicreader", script)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
out = {}
f = "rollouts/pi0-cpu.mp4"
movie = get(f, rev)
assert sha(movie) == sha(W / "data" / f)
stream = json.loads(
    subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,nb_frames",
            "-of",
            "json",
            str(movie),
        ]
    )
)["streams"][0]
out["video"] = {"path": f, "revision": rev, **stream, "sha256": sha(movie)}
f = "updates/pi0-proj-matched-cpu.safetensors.zst"
weights = get(f, rev)
assert sha(weights) == sha(W / "data" / f)
with weights.open("rb") as fin, zstandard.ZstdDecompressor().stream_reader(fin) as unp:
    delta = load_torch(unp.read())
root = Path("/data/s2/minseok/port-nov30/threeway/openpi")
with (
    np.load(root / "proj-matched-cpu.npz") as obs,
    np.load(root / "jax-feature.npz") as base,
):
    for k, field in [("weight_delta", "w"), ("bias_delta", "b")]:
        assert np.array_equal(delta[k].numpy(), obs[field] - base[field]), k
out["training_delta"] = {
    "path": f,
    "revision": rev,
    "sha256": sha(weights),
    "compared_fields": 2,
}
examples = [
    c.execute(
        "select source,field from fields join objects using(tensor_id) where pack='numeric/results-0001.tar.zst' and source like 'experiments/rdt2-assets/%/simulation/%' and field='actions' limit 1"
    ).fetchone(),
    (
        "experiments/port-nov30/threeway/policies/results/octo-rollout-cpu-actions.npz",
        "actions",
    ),
]
for n, (src, field) in enumerate(examples, 1):
    pack = c.execute(
        "select pack from fields join objects using(tensor_id) where source=? and field=?",
        (src, field),
    ).fetchone()[0]
    dest = target / f"tested-{n}.safetensors"
    if dest.exists():
        dest = target / f"tested-{n}-{time.time_ns()}.safetensors"
    row = reader.extract_result(src, field, dest, revision=rev)
    a = load_file(dest)["value"]
    orig = Path("/data/s2/minseok") / src.removeprefix("experiments/")
    with np.load(orig, allow_pickle=False) as reference:
        expected = reference[field]
        assert (
            expected.shape == a.shape
            and expected.dtype == a.dtype
            and a.tobytes() == expected.tobytes()
        )
    out[f"tensor_{n}"] = {
        "source": src,
        "field": field,
        "pack": pack,
        "shape": list(a.shape),
        "revision": rev,
        "safetensors_sha256": sha(dest),
        "byte_equal_to_original": True,
    }
(W / "public-restore-verified.json").write_text(json.dumps(out, indent=2) + "\n")
print("verified video, training delta and two independent rollout tensors")
