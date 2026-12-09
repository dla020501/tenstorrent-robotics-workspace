"""Select locally computed fields, then serialize only dense numerical values into independent SafeTensors."""

import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import struct
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import torch

W = Path(__file__).resolve().parent
B = W.parent
D = W / "data"
(D / "numeric").mkdir(exist_ok=True)
c = sqlite3.connect(W / "provenance.db")
c.execute("attach ? as h", (str(B / "private/hf.db"),))
r = sqlite3.connect(W / "results.sqlite")
r.executescript(
    "create table objects(tensor_id text primary key,pack text,dtype text,shape text,raw_bytes integer);create table fields(source text,field text,tensor_id text,primary key(source,field));create table packs(name text primary key,sha text,size integer);"
)


def classof(path):
    if path.startswith(
        (
            "workspace/workspace/RDT2/outputs/tenstorrent/",
            "experiments/rdt2-assets/evidence/",
        )
    ):
        return "rdt"
    if path.startswith(
        (
            "experiments/port-nov30/",
            "experiments/fp32-nov29/",
            "experiments/marl-nov25/",
            "experiments/marl-nov27/",
            "workspace/workspace/outputs/tt_isaac/",
            "experiments/vla-web-replays/robot/generated/",
            "experiments/ttest-fresh/rdt2-gpu-rollout/",
        )
    ):
        return "other"
    return ""


def pick(p, fmt, field):
    group = classof(p)
    parts = set(p.split("/"))
    name = Path(p).name
    keys = field.split("/")
    key = keys[0]
    if not group or parts & {
        "inputs",
        "vendor",
        "runtime",
        "site-packages",
        "install_cache",
        "qa",
        "checkpoints",
        "checkouts",
        "src",
        "downloads",
        "actions_weight_cache",
        "weight_cache",
        "native-cache",
        "port",
        "code",
        "data_raw",
        "raw_inputs",
    }:
        return False
    if fmt == ".npy":
        return (
            name.endswith(".actions.npy")
            or (
                "/simulation/" in p
                and re.fullmatch(r"(?:action|oracle)_\d+\.npy", name)
            )
            or (
                "changh95_p150_20261124" in parts
                and re.fullmatch(r"action_\d+\.npy", name)
            )
            or (
                "/policy/logs/" in p
                and ("latency-x8" in parts or "latency-survey" in parts)
                and re.fullmatch(r"[a-z0-9_]+_b\d+\.npy", name)
            )
            or (group == "rdt" and "sim_dataset" in parts and name == "action.npy")
        )
    if fmt == ".npz":
        if group == "rdt":
            return (
                "/simulation/" in p
                and re.fullmatch(r"action_\d+\.npz", name)
                and key in {"actions", "anchors"}
            ) or (
                "pi05_live" in parts
                and name in {"CPU_raw.npz", "NPU_raw.npz"}
                and key in {"actions", "norm"}
            )
        if p.startswith("workspace/workspace/outputs/tt_isaac/"):
            return key in {
                "actual",
                "expected",
                "candidate",
                "dynamics",
                "states",
                "controls",
                "contact_counts",
                "out0",
                "out1",
                "out2",
                "efc_J",
                "efc_D",
                "efc_aref",
                "stats",
                "dist",
                "pos",
            } or key.startswith(("actual_", "selected_efc_", "whole_efc_"))
        if parts & {
            "native_runs",
            "native_upper",
            "author_runs",
            "rollouts",
            "forge-rollouts",
            "trajectories",
            "holdout32",
            "extra",
            "videos",
            "clips",
            "results",
            "repeatability",
            "fastcpu",
            "simulator-runs",
            "trace-control",
            "diagnostic",
        } or name.startswith(("collect_", "eval_", "replay_", "parity_", "fixed_")):
            return key in {
                "root",
                "dof",
                "actions",
                "observations",
                "rewards",
                "distance",
                "obs",
                "action",
                "reward",
                "frames_t",
                "next_obs",
                "done",
                "final",
                "qpos",
                "state",
                "body",
                "actor_outputs",
                "lower_outputs",
                "actor_inputs",
                "lower_inputs",
                "cpu",
                "tt",
                "xla",
                "ttnn",
                "native_cpu",
                "vector_cpu",
                "vector_npu",
                "native_dot_cpu",
                "native_dot_npu",
                "norm",
            }
        if "threeway" in parts:
            return key in {
                "dw",
                "gold_weight_grad",
                "gradient",
                "loss",
                "forward",
                "logp",
            } or (name.startswith("proj-") and key == "y")
        return False
    if fmt not in {".pt", ".pth"}:
        return False
    if group == "rdt":
        if name in {
            "gradients.pt",
            "fp32_probe_gradients.pt",
            "selected_gradients.pt",
            "cpu_first_gradients.pt",
            "native_first_gradients.pt",
        } or re.fullmatch(r"(CPU|NPU)\d+_third_batch_gradients\.pt", name):
            # These writers save dictionaries of autograd/native gradients and their forward controls.
            return True
        if p.endswith("/cpu_flash_fexp_audit/evidence.pt") and key == "actual":
            return True
        if name in {"CPU_raw.pt", "NPU_raw.pt"}:
            return key in {"taps", "actions", "predictions", "logits"}
        return (
            key
            in {
                "loss",
                "losses",
                "grad",
                "grads",
                "gradients",
                "pixel_gradients",
                "feature_gradients",
                "pixel_grad",
                "input_grad",
                "logit_grad",
                "actual_loss",
                "expected_loss",
                "actual_gradient",
                "expected_gradient",
                "actual_gradients",
                "expected_gradients",
                "grad_input",
                "grad_weight",
                "prediction",
                "predictions",
                "logits",
                "actual_logits",
                "expected_logits",
                "selected_logits",
                "raw_logits",
                "cached_logits",
                "actual_forward",
                "expected_forward",
                "math_expected_forward",
                "block_outputs",
                "final_hidden",
                "hidden_states",
                "cached_hidden",
                "precision_errors",
                "condition_partials",
            }
            or (name == "device.pt" and key == "actual" and len(keys) == 1)
            or (
                "vq_" in p
                and name == "evidence.pt"
                and key in {"scores", "native_ids", "normalized", "actions"}
                and "raw_inputs" not in keys
            )
        )
    return key in {
        "loss",
        "losses",
        "grad",
        "gradients",
        "gradient",
        "weight_grad",
        "bias_gradient",
        "gold_weight_grad",
        "forward",
        "expected_gradient",
        "actual_gradient",
        "reference_logits",
        "reference_full_logits",
        "prediction",
        "predictions",
        "logits",
    } and not (parts & {"data", "download", "demonstrations"})


class Buffer:
    def __init__(self, header, data):
        self.header = header
        self.mem = data
        self.pos = 0

    def read(self, size):
        n = len(self.header)
        i = self.pos
        j = i + size
        self.pos = j
        if i >= n:
            return self.mem[i - n : j - n]
        return self.header[i : min(j, n)] + bytes(self.mem[: max(0, j - n)])


types = {
    "torch.float32": "F32",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.float64": "F64",
    "torch.int8": "I8",
    "torch.uint8": "U8",
    "torch.int16": "I16",
    "torch.uint16": "U16",
    "torch.int32": "I32",
    "torch.uint32": "U32",
    "torch.int64": "I64",
    "torch.uint64": "U64",
    "torch.bool": "BOOL",
}


class Writer:
    def __init__(self):
        self.nr = 0
        self.tar = None
        self.used = 0
        self.seen = set()

    def end(self):
        if self.tar is None:
            return
        self.tar.close()
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("zstd")
        self.fp.close()
        self.tmp.rename(D / self.rel)
        with (D / self.rel).open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        r.execute(
            "insert into packs values(?,?,?)",
            (self.rel, h, (D / self.rel).stat().st_size),
        )
        r.commit()
        self.tar = None

    def put(self, tensor):
        v = tensor.detach().cpu().contiguous()
        dtype = types[str(v.dtype)]
        shape = list(v.shape)
        view = memoryview(v.reshape(-1).view(torch.uint8).numpy()).cast("B")
        payload = json.dumps(
            {"value": {"dtype": dtype, "shape": shape, "data_offsets": [0, len(view)]}},
            separators=(",", ":"),
        ).encode()
        payload += b" " * (-len(payload) % 8)
        header = struct.pack("<Q", len(payload)) + payload
        h = hashlib.sha256(header)
        h.update(view)
        key = h.hexdigest()
        if key not in self.seen:
            if self.tar is None or self.used >= 384 * 1024**2:
                self.end()
                self.nr += 1
                self.rel = f"numeric/results-{self.nr:04d}.tar.zst"
                self.tmp = (D / self.rel).with_suffix(".partial")
                self.fp = self.tmp.open("wb")
                self.proc = subprocess.Popen(
                    ["zstd", "-q", "-T4", "-2", "-c"],
                    stdin=subprocess.PIPE,
                    stdout=self.fp,
                )
                self.tar = tarfile.open(
                    fileobj=self.proc.stdin, mode="w|", copybufsize=2**20
                )
                self.used = 0
            ti = tarfile.TarInfo(key + ".safetensors")
            ti.size = len(header) + len(view)
            self.tar.addfile(ti, Buffer(header, view))
            self.seen.add(key)
            self.used += ti.size
            r.execute(
                "insert into objects values(?,?,?,?,?)",
                (
                    key,
                    self.rel,
                    dtype,
                    json.dumps(shape, separators=(",", ":")),
                    len(view),
                ),
            )
        return key


def fieldof(obj, key):
    for part in key.split("/") if key else []:
        if isinstance(obj, (list, tuple)):
            obj = obj[int(part)]
        elif part in obj:
            obj = obj[part]
        else:
            obj = obj[int(part)]
    return obj


def main():
    torch.set_num_threads(1)
    w = Writer()
    origs = c.execute(
        "select h.digest.sha,c.path,c.source from h.candidate c join h.digest using(inode) order by c.path"
    ).fetchall()
    per = {}
    for sha, path, src in origs:
        per.setdefault(sha, []).append((path, src))
    for sha, fmt, metadata in c.execute("select sha,fmt,keys from shape order by sha"):
        fields = json.loads(metadata)
        plan = {}
        for p, src in per[sha]:
            for key, dtype, shape in fields:
                if pick(p, fmt, key) and not any(
                    x in dtype for x in ["object", "str", "<U", "|S", "void"]
                ):
                    plan.setdefault(key, []).append(p)
        if not plan:
            continue
        file = Path(per[sha][0][1])
        if fmt in {".pt", ".pth"}:
            obj = torch.load(file, weights_only=True, mmap=True, map_location="cpu")
        else:
            obj = np.load(
                file, allow_pickle=False, mmap_mode="r" if fmt == ".npy" else None
            )
        for k, paths in plan.items():
            if fmt.startswith(".p"):
                val = fieldof(obj, k)
            else:
                val = torch.from_numpy(
                    np.array(obj[k] if fmt == ".npz" else obj, copy=True)
                )
            if str(val.dtype) not in types:
                continue
            token = w.put(val)
            r.executemany(
                "insert into fields values(?,?,?)",
                [(p, k or "value", token) for p in paths],
            )
        if fmt == ".npz":
            obj.close()
        del obj, val
    w.end()
    r.commit()
    print(
        r.execute("select count(*),sum(size) from packs").fetchone(),
        r.execute("select count(*), count(distinct source) from fields").fetchone(),
        flush=True,
    )


if __name__ == "__main__":
    main()
