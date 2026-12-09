import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

W = Path(__file__).resolve().parent
D = W / "data"
out = D / "updates"
out.mkdir(exist_ok=True)
h = sqlite3.connect(W.parent / "private/hf.db")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def known(sha):
    row = h.execute(
        "select min(c.source) from candidate c join digest d using(inode) where d.sha=?",
        (sha,),
    ).fetchone()
    p = Path(row[0])
    assert digest(p) == sha
    return p


recs = []


def store(name, source, base, values):
    target = out / (name + ".safetensors")
    save_file(
        {a: v.detach().cpu().contiguous() for a, v in values.items()}, str(target)
    )
    subprocess.run(["zstd", "-q", "-T4", "-3", "--rm", str(target)], check=True)
    recs.append(
        dict(
            file="updates/" + target.name + ".zst",
            experiment=source,
            base_sha256=base,
            tensors=len(values),
            sha256=digest(Path(str(target) + ".zst")),
        )
    )


root = Path("/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116")
prior = None
for p in sorted(root.glob("checkpoint_audit_[0-9]*.json")):
    a = json.load(p.open())
    assert a["passed"]
    init = a["initial_weights_sha256"]
    final = a["weights_sha256"]
    if prior != init:
        basefile = Path(
            torch.load(
                root / "cpu_first_step.pt",
                weights_only=True,
                mmap=True,
                map_location="meta",
            )["initial_weights"]
        )
        assert digest(basefile) == init
        base = torch.load(basefile, weights_only=True, mmap=True, map_location="cpu")
        prior = init
    trained = torch.load(known(final), weights_only=True, mmap=True, map_location="cpu")
    assert base.keys() == trained.keys()
    changes = {}
    for name, v in trained.items():
        assert (
            v.shape == base[name].shape
            and v.dtype == torch.float32
            and base[name].dtype in {torch.float32, torch.bfloat16}
        )
        if not torch.equal(v, base[name]):
            changes[name] = v - base[name].float()
    assert len(changes) == a["changed_active_parameters"], (
        len(changes),
        a["changed_active_parameters"],
    )
    store("rdt2-fm-step-" + str(a["native_optimizer_steps"]), p.name, init, changes)
    del changes, trained
torch.set_num_threads(1)
root = Path("/data/s2/minseok/marl-nov27/adam_control")
for arm in ("cpu", "xla"):
    report = json.loads((root / arm / "raw.json").read_text())
    init = report["source_sha256"]["input.pt"]
    base = torch.load(known(init), weights_only=True, mmap=True, map_location="cpu")
    samples = torch.load(
        root / arm / "states.pt", weights_only=True, mmap=True, map_location="cpu"
    )
    v = {}
    for mode, groups in samples.items():
        for group, epochs in groups.items():
            for step, record in enumerate(epochs, 1):
                v[f"{mode}.{group}.epoch{step}.delta"] = (
                    record["weights"] - base[group]["weights"]
                )
    store("mapush-adam-" + arm, "fixed-gradient optimizer replay", init, v)
root = Path("/data/s2/minseok/port-nov30/threeway/openpi")
with np.load(root / "jax-feature.npz", allow_pickle=False) as b:
    init = hashlib.sha256(b["w"].tobytes() + b["b"].tobytes()).hexdigest()
    for f in sorted(root.glob("proj-*.npz")):
        rep = json.load(f.with_suffix(".json").open())
        assert rep["source_weights_sha256"] == init
        with np.load(f, allow_pickle=False) as v:
            store(
                "pi0-" + f.stem,
                "final action projection FP32",
                init,
                {
                    "weight_delta": torch.from_numpy(v["w"] - b["w"]),
                    "bias_delta": torch.from_numpy(v["b"] - b["b"]),
                },
            )
root = Path("/data/s2/minseok/port-nov30/threeway/heads")
for name in ("adapter_torch", "merge_tall", "oft_torch"):
    bfile = root / (name + "-features.pt")
    base = torch.load(bfile, weights_only=True, mmap=True, map_location="cpu")["weight"]
    init = hashlib.sha256(base.contiguous().numpy().tobytes()).hexdigest()
    for arm in ("author-cpu", "native-tt", "skill-tt"):
        p = root / (name + "-" + arm + ".pt")
        if not p.is_file():
            continue
        v = torch.load(p, weights_only=True, mmap=True, map_location="cpu")
        assert v["w_after"].shape == base.shape
        store(
            name + "-" + arm,
            "final projection one SGD update",
            init,
            {
                "weight_delta": v["w_after"] - base,
                "weight_gradient": v["dw"],
                "prediction": v["output"],
            },
        )
(out / "index.json").write_text(json.dumps(recs, indent=2) + "\n")
print("delta artifacts", len(recs), flush=True)
