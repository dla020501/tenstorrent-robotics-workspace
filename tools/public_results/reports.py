import csv
import gzip
import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

W = Path(__file__).resolve().parent
D = W / "data"
reports = D / "reports"
vid = D / "rollouts"
vid.mkdir(exist_ok=True)
site = Path("/workspace/workspace/outputs/blackhole-vla-training-public/dist")
native = site / "data/native"


def write(name, cols, rows):
    with (reports / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


movies = []


def movie(file, expected, label, arm, steps, success, note):
    path = site / "clips/native" / file
    actual = sha(path)
    assert actual == expected, (file, expected, actual)
    inf = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,nb_frames,duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    shutil.copyfile(path, vid / file)
    movies.append(
        [
            label,
            arm,
            steps,
            json.dumps(success),
            file,
            inf["nb_frames"],
            inf["duration"],
            actual,
            note,
        ]
    )


for model in ("pi0", "octo"):
    j = json.loads((native / (model + "-episodes.json")).read_text())
    for arm, v in j["arms"].items():
        name = model + "-" + arm + ".mp4"
        movie(
            name,
            v.get("video_sha256", v.get("sha256")),
            model,
            arm,
            v["steps"],
            v["success"],
            "LIBERO Object, task 0, initial state 0. Single saved evaluation per arm.",
        )
for v in json.loads((native / "physics-movies.json").read_text()):
    movie(
        v["file"],
        v["sha256"],
        v["name"],
        "paired render",
        "",
        v.get("results"),
        v["note"],
    )
write(
    "rollout-videos.csv",
    [
        "case",
        "arm",
        "steps",
        "observed_success",
        "file_in_rollouts",
        "video_frames",
        "duration_s",
        "sha256",
        "evaluation",
    ],
    movies,
)
base = Path("/data/s2/minseok/fp32-nov29/latency-x8/policy/logs")
cols = [
    "tag",
    "device",
    "form",
    "batch",
    "n",
    "warmup_calls",
    "first_call_ms",
    "median_ms",
    "p95_ms",
    "q25_ms",
    "q75_ms",
    "min_ms",
    "max_ms",
    "host_timing",
    "torch_intra",
    "torch_inter",
]
write(
    "mapush-pcie-x8-latency.csv",
    cols,
    (
        [j[k] for k in cols]
        for p in sorted(base.glob("*.json"))
        if (j := json.loads(p.read_text())).get("median_ms") is not None
    ),
)
source = Path("/data/s2/minseok/marl-nov27/adam_control/epochs.csv")
with source.open() as f:
    rows = list(csv.reader(f))
    for row in rows:
        if any(len(v) > 160 or "://" in v or "/workspace" in v for v in row):
            raise ValueError("unexpected epoch column")
write("mapush-adam-epochs.csv", rows[0], rows[1:])
matrix = json.loads((native / "matrix.json").read_text())
metric = re.compile(
    r"loss|rmse|mae|max_abs|mean_abs|cosine|correlation|success|steps|median_ms|p95_ms|accuracy|_error|grad_norm|reward|fallback_count|changed|first_call_ms|latency|seconds",
    re.I,
)


def collect(obj, keys):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if re.fullmatch(r"[\w. +()\[\]-]{1,105}", k):
                yield from collect(v, keys + [k])
    elif isinstance(obj, list):
        if len(obj) <= 400 and all(isinstance(x, dict) for x in obj):
            for i, v in enumerate(obj):
                yield from collect(v, keys + [str(i)])
    elif isinstance(obj, (int, float, bool)) and keys and metric.search(keys[-1]):
        yield ".".join(keys), str(obj)


rows = []
for model in matrix:
    f = native / (model["id"] + ".json")
    for key, val in collect(json.loads(f.read_text()), []):
        rows.append([model["id"], key, val])
write("model-metrics.csv", ["model", "field_in_measured_report", "value"], rows)
print("movies", len(movies), "metric rows", len(rows))
