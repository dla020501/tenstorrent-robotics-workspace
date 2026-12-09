import concurrent.futures
import csv
import json
import sqlite3
import urllib.parse
from pathlib import Path

import httpx
from huggingface_hub import HfApi

W = Path(__file__).resolve().parent
D = W / "data"
O = D / "sources"
O.mkdir(exist_ok=True)
old = json.load(open("/workspace/workspace/outputs/vla7/provenance.json"))
r = []
sources = {}


def add(id, kind, rev="", role="experiment inventory", url=""):
    key = (kind, id, rev)
    if key not in sources:
        sources[key] = {
            "id": id,
            "kind": kind,
            "revision": rev,
            "role": role,
            "url": url,
        }


for repo, v in old["huggingface"].items():
    add(
        repo,
        "model",
        v["current_resolved_revision"],
        "recorded model / conversion inventory",
    )
for m in ("sources.json", "vlm_sources.json"):
    for v in json.load(open("/data/s2/minseok/rdt2-assets/" + m))["sources"]:
        add(
            v["repo_id"],
            v.get("repo_type", "model"),
            v["revision"],
            "RDT2 pinned acquisition",
        )
add(
    "robotics-diffusion-transformer/RDT2-FM",
    "model",
    "f803808e3f79c77bba8bb4f3326e83d04e60783a",
    "matched initialization for the published RDT2 weight deltas",
)
add(
    "cyrusneary/octo-finetuned-libero",
    "model",
    "f8a0888cfa7ef3be072417eb012339464a9bb6dc",
    "Octo JAX LIBERO step 60000",
)
for repo in [
    "lerobot/aloha_sim_transfer_cube_human",
    "lerobot/pusht",
    "lesjie/dexvla_example_data",
    "hssd/hssd-models",
]:
    add(repo, "dataset", "", "upstream data; HSSD requires approval")
for id in [
    "lesjie/scale_dp_h",
    "enfuse/edgevla-tiny-fmb",
    "nvidia/GR00T-N1.5-3B",
    "HuggingFaceVLA/smolvla_libero",
]:
    add(id, "model", "", "related release or control; see comparison protocol")
for v in csv.DictReader(
    open("/data/s2/minseok/fp32-nov29/inventory/huggingface.csv", encoding="utf-8-sig")
):
    if any(x in v["repo"] for x in ("rdt2", "pi05", "vla-jepa", "xvla")):
        add(v["repo"], "model", v["revision"], "changh95 Tenstorrent port catalog")
for label, v in old["git"].items():
    url = v["url"].removesuffix(".git")
    add(
        url.split("github.com/")[-1],
        "github",
        v["commit"],
        "upstream code and download instructions",
        url + "/tree/" + v["commit"],
    )
for label in [
    "MAPush",
    "Decentralized-Pinch-Lift-Move",
    "RDT2",
    "BeyondMimic",
    "humanoid-bench",
    "IsaacSim",
    "mujoco",
]:
    c = sqlite3.connect(W.parent / "private/catalog.sqlite")
    row = c.execute(
        "select origin,head from trees where path=?", ("workspace/workspace/" + label,)
    ).fetchone()
    c.close()
    if row:
        url = row[0].removesuffix(".git")
        add(
            url.split("github.com/")[-1],
            "github",
            row[1],
            "upstream simulation / project release",
            url + "/tree/" + row[1],
        )
details = json.load(
    open(
        "/workspace/workspace/outputs/blackhole-vla-training-public/dist/data/native/origins.json"
    )
)["models"]
for label, url in [
    ("HumanVLA pretrained policy", details["humanvla"]["official"]["checkpoint"]),
    (
        "HumanVLA HITR",
        "https://drive.google.com/drive/folders/1nKpy4bRy7QTg_bzCj4mYoaWTCnW8Cgi7",
    ),
    ("EdgeVLA original archive", details["edgevla"]["official"]["author_checkpoint"]),
    (
        "Pi0 original JAX checkpoint",
        "https://console.cloud.google.com/storage/browser/openpi-assets/checkpoints/pi0_libero",
    ),
    ("FlowPolicy expert data generation", "https://github.com/zql-kk/FlowPolicy#-data"),
    ("DiVLA paper project", "https://diffusion-vla.github.io/"),
    ("LIBERO benchmark", "https://github.com/Lifelong-Robot-Learning/LIBERO"),
]:
    add(label, "external", "", "author/supplier download route", url)
hf = sqlite3.connect(W.parent / "private/hf.db")
wanted = {v for (v,) in hf.execute("select sha from digest")}
wanted.update(
    v.get("sha256") for v in old["weight_files"].values() if isinstance(v, dict)
)
for m in ("sources.json", "vlm_sources.json"):
    for src in json.load(open("/data/s2/minseok/rdt2-assets/" + m))["sources"]:
        wanted.update(v.get("sha256") for v in src["files"])
wanted.update(
    r["base_sha256"]
    for r in json.loads((D / "updates/index.json").read_text())
    if r["file"].startswith("updates/rdt2-")
)
wanted.add(
    json.load(
        open(
            "/workspace/workspace/outputs/blackhole-vla-training-public/dist/data/native/octo-episodes.json"
        )
    )["arms"]["cpu"]["checkpoint_sha256"]
)


def check(entry):
    entry = dict(entry)
    files = []
    k = entry["kind"]
    if k in ("model", "dataset"):
        prefix = (
            "https://huggingface.co/"
            + ("datasets/" if k == "dataset" else "")
            + entry["id"]
        )
        try:
            api = HfApi(token=False)
            get = api.model_info if k == "model" else api.dataset_info
            item = get(
                entry["id"], revision=entry["revision"] or None, files_metadata=True
            )
            if not entry["revision"]:
                entry["revision"] = item.sha
            state = "gated" if item.gated else "metadata accessible"
            for v in item.siblings or []:
                if v.lfs and v.lfs.sha256 in wanted:
                    files.append(
                        (
                            entry["id"],
                            entry["revision"],
                            v.rfilename,
                            v.lfs.sha256,
                            prefix
                            + "/resolve/"
                            + entry["revision"]
                            + "/"
                            + urllib.parse.quote(v.rfilename),
                        )
                    )
        except Exception as e:
            state = "metadata check " + str(
                getattr(getattr(e, "response", None), "status_code", type(e).__name__)
            )
        entry["url"] = prefix + (
            "/tree/" + entry["revision"] if entry["revision"] else ""
        )
    else:
        try:
            with (
                httpx.Client(follow_redirects=True, timeout=12) as cl,
                cl.stream("GET", entry["url"]) as resp,
            ):
                state = "HTTP " + str(resp.status_code)
        except httpx.HTTPError as e:
            state = type(e).__name__
    entry["access_check"] = state
    return entry, files


matched = []
with concurrent.futures.ThreadPoolExecutor(12) as pool:
    for entry, files in pool.map(check, sources.values()):
        r.append(entry)
        matched.extend(files)
with (O / "download-sources.csv").open("w", newline="") as f:
    w = csv.DictWriter(
        f, fieldnames=["id", "kind", "role", "url", "revision", "access_check"]
    )
    w.writeheader()
    w.writerows(r)
with (O / "file-hash-matches.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["supplier", "revision", "upstream_file", "sha256", "download_url"])
    w.writerows(sorted(set(matched)))
print("source entries", len(r), "digest matches", len(set(matched)), flush=True)
