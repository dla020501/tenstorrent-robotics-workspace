import collections
import hashlib
import json
import os
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import torch

B = Path(__file__).resolve().parents[1]
src = sqlite3.connect(B / "private/hf.db")
d = sqlite3.connect(B / "public-work/provenance.db")
d.executescript(
    "create table if not exists shape(sha text primary key,fmt text,descr text,keys text);"
)


def walk(x, path, keys, depth=0):
    if torch.is_tensor(x):
        keys.append(["/".join(path), str(x.dtype), list(x.shape)])
        return
    if depth > 8:
        return
    if isinstance(x, dict):
        for k, v in x.items():
            walk(v, path + [str(k)], keys, depth + 1)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            walk(v, path + [str(i)], keys, depth + 1)


rows = src.execute(
    "select min(c.source),d.sha from candidate c join digest d using(inode) group by d.sha"
).fetchall()
for i, (s, h) in enumerate(rows):
    p = Path(s)
    ext = p.suffix.lower()
    fields = []
    desc = ""
    if ext not in (".pt", ".pth", ".npz", ".npy"):
        continue
    if any(
        k in p.parts
        for k in [
            "weight_cache",
            "actions_weight_cache",
            "install_cache",
            "cache",
            "native-cache",
        ]
    ):
        continue
    try:
        if ext in (".pt", ".pth"):
            if not zipfile.is_zipfile(p):
                continue
            obj = torch.load(p, weights_only=True, mmap=True, map_location="meta")
            walk(obj, [], fields)
            desc = (
                ",".join(str(k) for k in list(obj)[:30])
                if isinstance(obj, dict)
                else type(obj).__name__
            )
        elif ext == ".npz":
            with zipfile.ZipFile(p) as z:
                if any(not a.endswith(".npy") or "/" in a for a in z.namelist()):
                    continue
                for a in z.namelist():
                    with z.open(a) as f:
                        ver = np.lib.format.read_magic(f)
                        shape, _, dtype = np.lib.format._read_array_header(f, ver)
                    fields.append([a[:-4], str(dtype), list(shape)])
            desc = ",".join(k[0] for k in fields)
        else:
            a = np.load(p, allow_pickle=False, mmap_mode="r")
            fields = [["", str(a.dtype), list(a.shape)]]
            desc = str(a.dtype)
    except Exception as e:
        desc = "ERROR " + type(e).__name__
        fields = []
    d.execute(
        "insert or replace into shape values(?,?,?,?)",
        (h, ext, desc, json.dumps(fields, separators=(",", ":"))),
    )
    if i % 200 == 0:
        d.commit()
d.commit()
