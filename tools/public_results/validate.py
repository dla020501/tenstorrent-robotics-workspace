import concurrent.futures
import hashlib
import json
import os
import sqlite3
import struct
import sys
import tarfile
from pathlib import Path

W = Path(os.environ.get("RESULTS_WORKDIR", Path(__file__).resolve().parent))
D = W / "data"
sys.path.insert(0, str(W.parent / "private/packages"))
import zstandard as zstd


def db():
    return sqlite3.connect(
        "file:" + str(W / "results.sqlite") + "?mode=ro", uri=True, timeout=120
    )


def validate(row):
    name, sha, size = row
    p = D / name
    with p.open("rb") as f:
        assert (
            p.stat().st_size == size
            and hashlib.file_digest(f, "sha256").hexdigest() == sha
        )
    con = db()
    expected = {
        key: (dt, json.loads(shape), length)
        for key, dt, shape, length in con.execute(
            "select tensor_id,dtype,shape,raw_bytes from objects where pack=?", (name,)
        )
    }
    con.close()
    count = len(expected)
    with (
        p.open("rb") as raw,
        zstd.ZstdDecompressor().stream_reader(raw) as stream,
        tarfile.open(fileobj=stream, mode="r|") as arc,
    ):
        for member in arc:
            key = member.name.removesuffix(".safetensors")
            dt, shape, length = expected.pop(key)
            f = arc.extractfile(member)
            n = f.read(8)
            header = f.read(struct.unpack("<Q", n)[0])
            data = json.loads(header)
            assert data == {
                "value": {"dtype": dt, "shape": shape, "data_offsets": [0, length]}
            }, key
            assert member.size == 8 + len(header) + length, key
            h = hashlib.sha256(n + header)
            while b := f.read(2**20):
                h.update(b)
            assert h.hexdigest() == key, key
    assert not expected, name
    return name, count


if __name__ == "__main__":
    with db() as connection:
        rows = connection.execute(
            "select name,sha,size from packs order by name"
        ).fetchall()
        expected = connection.execute("select count(*) from objects").fetchone()[0]
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        counts = dict(pool.map(validate, rows))
    if not rows or sum(counts.values()) != expected:
        raise ValueError("Per-shard tensor counts differ from the source index")
    print(f"Verified {len(counts)} packs and {expected} indexed arrays")
