"""Download the shard for a measured tensor and verify its bytes. Requires huggingface_hub, zstandard and safetensors."""

import argparse
import csv
import gzip
import hashlib
import tarfile
from pathlib import Path

import zstandard
from huggingface_hub import HfApi, hf_hub_download

REPO = "dla020501/tenstorrent-robotics-experiment-results"


def extract_result(source, field, destination, revision=None):
    revision = revision or HfApi().dataset_info(REPO).sha

    def fetch(path):
        return hf_hub_download(REPO, path, repo_type="dataset", revision=revision)

    with gzip.open(fetch("index/tensor-fields.csv.gz"), "rt", newline="") as stream:
        row = next(
            (
                r
                for r in csv.DictReader(stream)
                if r["source"] == source and r["field"] == field
            ),
            None,
        )
    if row is None:
        raise KeyError((source, field))
    with (
        open(fetch(row["pack"]), "rb") as raw,
        zstandard.ZstdDecompressor().stream_reader(raw) as frames,
    ):
        with tarfile.open(fileobj=frames, mode="r|") as archive:
            for member in archive:
                if member.name == row["safetensors_sha256"] + ".safetensors":
                    data = archive.extractfile(member).read()
                    if hashlib.sha256(data).hexdigest() != row["safetensors_sha256"]:
                        raise ValueError("Result checksum mismatch")
                    with destination.open("xb") as out:
                        out.write(data)
                    return row
    raise ValueError("Tensor missing from its indexed archive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("field")
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    print(extract_result(args.source, args.field, args.output, args.revision))
