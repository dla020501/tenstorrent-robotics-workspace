"""Recompute MAPush first-episode counts or decPLM lift-and-move scores from simulator records."""

import argparse
import gzip
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    with gzip.open(ROOT / "reports" / name, "rt") as f:
        return json.load(f)


def mapush():
    runs = load("mapush-terminal-records.json.gz")
    summary = {}
    for arm, rows in runs.items():
        if [r["env_index"] for r in rows] != list(range(300)):
            raise ValueError(
                "Expected one terminal row for each of the 300 environments"
            )
        if any(r["success"] != r["flags"]["finished_buf"] for r in rows):
            raise ValueError("A success label differs from the simulator terminal flag")
        summary[arm] = {
            "episodes": len(rows),
            "successes": sum(r["flags"]["finished_buf"] for r in rows),
            "video_env2": rows[2],
        }
    if any(
        a["initial_sha256"] != b["initial_sha256"]
        for a, b in zip(runs["cpu"], runs["port"])
    ):
        raise ValueError("CPU and port initial states differ")
    return summary


def decplm():
    sys.path.insert(0, str(ROOT / "experiments/fp32-nov29/decplm"))
    from score_fp32 import score

    episodes = []
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for record in load("decplm-physx-measurements.json.gz"):
            for key in ("result", "measurements"):
                (directory / f"{key}.json").write_text(json.dumps(record[key]))
            evaluation = score(directory)
            metrics = {key: evaluation[key] for key in record["reference"]}
            if metrics != record["reference"]:
                raise ValueError(
                    f"Episode score differs for {evaluation['training']}/{evaluation['inference']} seed {evaluation['seed']}: {metrics}"
                )
            episodes.append(
                {
                    key: evaluation[key]
                    for key in ("training", "inference", "seed", "steps")
                }
                | metrics
            )
    return {
        "episodes": episodes,
        "successes": sum(r["local_success"] for r in episodes),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("mapush", "decplm"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = mapush() if args.case == "mapush" else decplm()
    if args.out:
        out = args.out
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix=f"{args.case}-scores-", dir=Path.cwd()))
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.case == "decplm":
        print(
            f"{result['successes']}/{len(result['episodes'])} episodes met the local lift-and-move criterion."
        )
    else:
        for arm, stats in result.items():
            print(f"{arm}: {stats['successes']}/{stats['episodes']} successes")
    print("Outputs:", out)


if __name__ == "__main__":
    main()
