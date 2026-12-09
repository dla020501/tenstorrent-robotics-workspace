"""Verify hashes, frame counts and durations for all original videos embedded in the README."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REV = "e88c6cf90c66f91b4a9001d3df1fe8015739bce0"
BASE = f"https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/resolve/{REV}/rollouts/"


def verify(path, row):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        sha = h.hexdigest()
    if sha != row["sha256"]:
        raise ValueError(f"Checksum differs: {path}")
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    video = json.loads(output)["streams"][0]
    if (
        video["codec_name"] != "h264"
        or int(video["nb_frames"]) != int(row["video_frames"])
        or abs(float(video["duration"]) - float(row["duration_s"])) > 0.001
    ):
        raise ValueError(f"Video metadata differs: {path}")
    return video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced/videos"))
    args = parser.parse_args()
    if not shutil.which("ffprobe"):
        parser.error("Install FFmpeg (including ffprobe) before running this command.")
    args.out.mkdir(parents=True, exist_ok=True)
    with (ROOT / "reports/rollout-videos.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        name = row["file_in_rollouts"]
        path = args.out / name
        if path.exists():
            video = verify(path, row)
        else:
            with tempfile.NamedTemporaryFile(dir=args.out, delete=False) as f:
                temp = Path(f.name)
            try:
                with urlopen(BASE + name, timeout=60) as src, temp.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                video = verify(temp, row)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        print(f"{name}: {video['nb_frames']} frames, {video['duration']} s")
    with (ROOT / "reports/marl-videos.csv").open() as stream:
        marl = list(csv.DictReader(stream))
    for row in marl:
        name = row["file_in_rollouts"]
        source = ROOT / "media" / name
        path = args.out / name
        video = verify(source, row)
        if path.exists():
            verify(path, row)
        else:
            shutil.copyfile(source, path)
        print(f"{name}: {video['nb_frames']} frames, {video['duration']} s")
    total = len(rows) + len(marl)
    print(
        f"{total}/{total} videos verified ({len(rows)} Hugging Face originals at {REV}, {len(marl)} in Git)."
    )


if __name__ == "__main__":
    main()
