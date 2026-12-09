import csv
import gzip
import hashlib
import io
import json
import sqlite3
from pathlib import Path

W = Path(__file__).resolve().parent
D = W / "data"
I = D / "index"
I.mkdir(exist_ok=True)
c = sqlite3.connect("file:" + str(W / "results.sqlite") + "?mode=ro", uri=True)


def csvtable(name, cols, rows):
    with (
        gzip.GzipFile(str(I / name), "wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as out,
    ):
        w = csv.writer(out)
        w.writerow(cols)
        w.writerows(rows)


csvtable(
    "tensor-fields.csv.gz",
    ["source", "field", "pack", "safetensors_sha256", "dtype", "shape", "raw_bytes"],
    c.execute(
        "select source,field,pack,tensor_id,dtype,shape,raw_bytes from fields join objects using(tensor_id) order by source,field"
    ),
)
c.execute("attach ? as orig", (str(W.parent / "private/hf.db"),))
families = {}
for (p,) in c.execute("select path from orig.candidate"):
    group = "/".join(p.split("/")[: 3 if p.startswith("workspace") else 2])
    families.setdefault(group, [0, 0])[0] += 1
for (p,) in c.execute("select distinct source from fields"):
    key = "/".join(p.split("/")[: 3 if p.startswith("workspace") else 2])
    families[key][1] += 1
with (I / "selection.csv").open("w", newline="") as s:
    w = csv.writer(s)
    w.writerow(
        ["source_group", "inventoried_paths", "paths_with_published_numeric_fields"]
    )
    w.writerows((k, *v) for k, v in sorted(families.items()))
print(
    c.execute("select count(*),count(distinct source) from fields").fetchone(),
    c.execute("select count(*),sum(raw_bytes) from objects").fetchone(),
    c.execute("select count(*),sum(size) from packs").fetchone(),
)
