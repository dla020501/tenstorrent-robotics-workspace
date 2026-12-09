"""Repeat a selected layer's weight-gradient contraction from recorded activations and loss derivatives."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "experiments/fp32-nov29/tasks"


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def native_weight_gradient(name, ref, x, dy, device):
    # For a fixed incoming derivative, a linear layer's weight gradient is independent of its weights.
    # Recreate the same author module and autograd entry point without distributing external weights.
    if name == "groot":
        sys.path.insert(0, str(ROOT / "experiments/port-nov30/threeway/policies"))
        from groot_author_linear import CategorySpecificLinear

        layer = CategorySpecificLinear(*ref["parameter_shape"]).to(device)
        category = torch.tensor([ref["category"]], dtype=torch.long, device=device)
        y = layer(x.contiguous().to(device)[None], category)[0]
    else:
        layer = torch.nn.Linear(x.shape[1], dy.shape[1], bias=ref["has_bias"]).to(
            device
        )
        y = layer(x.contiguous().to(device))
    y.detach().cpu()
    y.backward(dy.contiguous().to(device))
    if name == "groot":
        return layer.W.grad.detach().cpu()[ref["category"]].T.contiguous()
    return layer.weight.grad.detach().cpu()


def main():
    refs = json.loads((ROOT / "reports/vla-layer-references.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("cpu", "native", "port"))
    p.add_argument("--model", choices=("all", *refs), default="all")
    p.add_argument("--selector", type=int)
    p.add_argument("--node", type=int)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Also require each maximum error to match its archived value exactly.",
    )
    args = p.parse_args()
    if args.arm != "cpu" and (args.selector is None or args.node is None):
        p.error("For Blackhole supply --selector and --node.")
    if args.out:
        out = args.out
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix="vla-gradients-", dir=Path.cwd()))
    out = out.resolve()
    if args.arm == "native":
        os.chdir(out)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    backend = None
    if args.arm != "cpu":
        os.environ.update(
            TT_VISIBLE_DEVICES=str(args.selector),
            TT_METAL_VISIBLE_DEVICES=str(args.selector),
            EXPECTED_TT_NODE=str(args.node),
            EXPECTED_TT_WIDTH="8",
            PJRT_DEVICE="TT",
            XLA_STABLEHLO_COMPILE="1",
        )
        sys.path.insert(0, str(ROOT / "experiments/port-nov30/device-only-kernels"))
        from linkcheck import check

        if args.arm == "port":
            sys.path.insert(0, str(ROOT / "workspace/workspace"))
            sys.path.insert(0, str(TASKS))
            from vector_backend import TTBackend

            os.environ.update(
                FP32_RUN=str(out.resolve()), TT_WORKER_PYTHON=sys.executable
            )
            backend = TTBackend()
        else:
            import torch_xla
            from torch_xla.debug.metrics import executed_fallback_ops

            dev = torch_xla.device()
            if torch_xla.runtime.device_type() != "TT":
                raise RuntimeError("Expected a TT PJRT device")
    rows = []
    try:
        with np.load(
            ROOT / "reports/vla-layer-observations.npz", allow_pickle=False
        ) as data:
            for name in list(refs) if args.model == "all" else [args.model]:
                ref = refs[name]
                x = data[f"{name}_activation"]
                dy = data[f"{name}_cotangent"]
                if (
                    sha(x) != ref["activation_sha256"]
                    or sha(dy) != ref["cotangent_sha256"]
                ):
                    raise ValueError("Archived input checksum differs: " + name)
                x = torch.from_numpy(x)
                dy = torch.from_numpy(dy)
                cpu = dy.T @ x
                if args.arm == "port":
                    grad = backend.mm(dy.T, x, phase="backward")
                elif args.arm == "native":
                    grad = native_weight_gradient(name, ref, x, dy, dev)
                else:
                    grad = cpu
                if not torch.isfinite(grad).all():
                    raise ValueError("Nonfinite gradient: " + name)
                actual = float((cpu.double() - grad.double()).abs().max())
                hist = ref["historical_max_absolute_gradient_error"].get(args.arm, 0.0)
                row = dict(
                    model=name,
                    arm=args.arm,
                    shape=list(grad.shape),
                    cpu_gradient_matches_archive=sha(cpu.numpy())
                    == ref["cpu_gradient_sha256"],
                    max_abs_error_vs_cpu=actual,
                    historical_max_abs_error=hist,
                    sgd_increment_l2=float(
                        (-ref["learning_rate"] * grad.double()).norm()
                    ),
                )
                rows.append(row)
                print(json.dumps(row), flush=True)
        summary = {"rows": rows}
        if args.arm != "cpu":
            summary["pcie"] = check(backend.proc.pid) if backend else check()
            summary["fallback"] = (
                json.loads((out / "worker.json").read_text())["fallback"]
                if backend
                else executed_fallback_ops()
            )
        (out / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("Outputs:", out)
        if args.strict and any(
            r["max_abs_error_vs_cpu"] != r["historical_max_abs_error"] for r in rows
        ):
            raise SystemExit(
                "NPU error differs from the archived value; see result.json."
            )
        if not all(r["cpu_gradient_matches_archive"] for r in rows) or summary.get(
            "fallback"
        ):
            raise SystemExit(
                "CPU reference gradient differs or the device used a fallback; see result.json."
            )
    finally:
        if backend:
            backend.close()


if __name__ == "__main__":
    main()
