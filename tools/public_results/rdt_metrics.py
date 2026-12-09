import csv
import gzip
import hashlib
import io
import json
import math
import re
import sqlite3
from pathlib import Path

W = Path(__file__).resolve().parent
d = sqlite3.connect("file:" + str(W.parent / "private/files.db") + "?mode=ro", uri=True)
d.execute("attach ? as cat", (str(W.parent / "private/catalog.sqlite"),))
roots = (
    "experiments/rdt2-assets/evidence/",
    "workspace/workspace/RDT2/outputs/tenstorrent/",
)
metric = re.compile(
    r"(?:^|_)(?:loss(?:es)?|errors?|mae|rmse|nrmse|l2|cosine|pcc|success(?:es)?|steps|epochs?|reward|median_ms|p95_ms|latency_ms|wall_seconds|seconds|gradient_norm|grad_norm|changed_active_parameters|changed_elements|finite|passed)(?:_|$)",
    re.I,
)


def walk(a, k):
    if isinstance(a, dict):
        for key, v in a.items():
            if isinstance(key, str) and re.fullmatch(r"[\w .+-]{1,100}", key):
                yield from walk(v, k + [key])
    elif isinstance(a, list) and len(a) <= 1024 and all(isinstance(v, dict) for v in a):
        for i, v in enumerate(a):
            yield from walk(v, k + [str(i)])
    elif isinstance(a, (float, int, bool)) and k and metric.search(k[-1]):
        yield ".".join(k), str(a)


seen = set()
rows = 0
reports = 0
with (
    gzip.GzipFile(str(W / "data/reports/rdt2-measurements.csv.gz"), "wb", mtime=0) as z,
    io.TextIOWrapper(z, encoding="utf-8", newline="") as out,
):
    writer = csv.writer(out)
    writer.writerow(["experiment_report", "metric_path", "value"])
    for prefix in roots:
        for path, src in d.execute(
            "select i.path,i.source from item i join cat.files f on f.path=i.path where i.path like ? and i.path like '%.json' and i.size<=4000000 and f.storage in ('git','release') order by i.path",
            (prefix + "%",),
        ):
            parts = Path(path).parts
            if any(
                k
                in {
                    "cache",
                    "build",
                    "src",
                    "port",
                    "code",
                    "reports_cache",
                    "dataset",
                    "third_party",
                    "install_cache",
                    "qwen_processor",
                    "checkpoints",
                    "data",
                    "site-packages",
                    "vendor",
                    "shards",
                    "fixtures",
                    "reference_assets",
                }
                or k.endswith("_cache")
                or k.startswith(".")
                for k in parts
            ):
                continue
            if not re.search(
                r"(result|report|audit|summary|metrics|training|comparison|rollout|evaluation|precision|benchmark|gradient|loss|timing|step[0-9]|parity)",
                Path(path).stem,
                re.I,
            ):
                continue
            data = Path(src).read_bytes()
            key = hashlib.sha256(data).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            try:
                j = json.loads(data)
            except (UnicodeError, ValueError):
                continue
            matches = list(walk(j, []))
            if matches:
                reports += 1
                rows += len(matches)
                writer.writerows((path, k, v) for k, v in matches)
print(reports, rows)
