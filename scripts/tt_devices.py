"""List Tenstorrent PCIe links and optionally verify a runtime selector against an open device fd."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selector", type=int)
    p.add_argument("--node", type=int)
    args = p.parse_args()
    if (args.selector is None) != (args.node is None):
        p.error("Supply both --selector and --node to run the device probe.")
    nodes = sorted(
        (
            v
            for v in Path("/dev/tenstorrent").glob("*")
            if v.name.isdigit() and v.is_char_device()
        ),
        key=lambda v: int(v.name),
    )
    if args.selector is None:
        print("node\tPCI endpoint\tlink width\tlink speed\tupstream width")
        for v in nodes:
            n = v.stat().st_rdev
            ep = Path(f"/sys/dev/char/{os.major(n)}:{os.minor(n)}").resolve().parents[1]
            if (ep / "current_link_width").is_file():
                print(
                    v,
                    ep.name,
                    (ep / "current_link_width").read_text().strip(),
                    (ep / "current_link_speed").read_text().strip(),
                    (ep.parent / "current_link_width").read_text().strip(),
                    sep="\t",
                )
        return
    os.environ.update(
        TT_VISIBLE_DEVICES=str(args.selector),
        TT_METAL_VISIBLE_DEVICES=str(args.selector),
        EXPECTED_TT_NODE=str(args.node),
        EXPECTED_TT_WIDTH="8",
        PJRT_DEVICE="TT",
        XLA_STABLEHLO_COMPILE="1",
    )
    import torch
    import torch_xla
    from torch_xla.debug.metrics import executed_fallback_ops

    sys.path.insert(0, str(ROOT / "experiments/port-nov30/device-only-kernels"))
    from linkcheck import check

    if torch_xla.runtime.device_type() != "TT":
        raise RuntimeError("Expected a TT PJRT device.")
    torch_xla.set_custom_compile_options(
        {
            "optimization_level": "0",
            "math_fidelity": "hifi4",
            "fp32_dest_acc_en": "true",
        }
    )
    x = torch.tensor([1.25, 2.5], dtype=torch.float32).to(torch_xla.device())
    result = (x * x + x).cpu()
    if result.tolist() != [2.8125, 8.75] or executed_fallback_ops():
        raise RuntimeError("FP32 device probe differed or fell back to the host.")
    print(json.dumps(check(), indent=2))


if __name__ == "__main__":
    main()
