"""Serve the bundle's FP32 reference to the unmodified single-worker LIBERO client."""
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

root = Path("/workspace/vla-jepa-base-p150")
sys.path.insert(0, str(root / "code"))
sys.path.insert(0, str(root / "demo/harness"))

import tt_vla_jepa
import wire
from policy_server import file_sha, tree_digest
from tt_vla_jepa.api import VLAJEPA, resolve_tokenizer_dir
from tt_vla_jepa.reference.pipeline import VLAJEPAReference


def main():
    torch.set_num_threads(8)
    checkpoint = "/data/s2/minseok/vla-jepa/VLA-JEPA-LIBERO-735d9f69"
    model = VLAJEPAReference("libero", ckpt_dir=checkpoint, qwen_dir=str(resolve_tokenizer_dir()))
    digest, count = tree_digest(Path(tt_vla_jepa.__file__).parent)
    info = {
        "package": {"tree_sha256": digest, "version": tt_vla_jepa.__version__, "files": count},
        "harness": {"policy_server_sha256": file_sha(Path(__file__))},
        "model_info": {"backend": "VLAJEPAReference CPU FP32", "repo": model.spec.repo,
                       "revision": model.spec.revision, "torch": str(torch.__version__)},
        "state_mode": "lerobot", "cameras": model.spec.image_keys, "num_cameras": len(model.spec.image_keys),
        "num_steps": model.cfg.head.num_steps,
        "stats": {"action_min": model.stats["action"]["min"].tolist(), "action_max": model.stats["action"]["max"].tolist()},
    }
    path = Path(__file__).parent / "policy.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        listener.listen()
        print("CPU FP32 reference ready", flush=True)
        # One info probe followed by one persistent connection for the simulator worker.
        for _ in range(2):
            connection, _ = listener.accept()
            with connection:
                while connection.recv(1, socket.MSG_PEEK):
                    header, payload = wire.recv_msg(connection)
                    if header["type"] == "info":
                        wire.send_msg(connection, {"ok": True, "info": info})
                        continue
                    assert header["type"] == "infer"
                    images = np.frombuffer(payload, dtype=np.uint8).reshape(2, 224, 224, 3).copy()
                    begin = time.perf_counter()
                    out = model(list(images), header["instruction"], torch.tensor(header["state"]),
                                VLAJEPA.make_noise(header["seed"]))
                    elapsed_ms = (time.perf_counter() - begin) * 1000
                    wire.send_msg(connection, {"ok": True, "actions": out["actions"].reshape(7, 7).tolist(),
                                               "actions_normalized": out["actions_norm"].reshape(7, 7).tolist(),
                                               "call_ms": elapsed_ms, "timing_ms": {"total": elapsed_ms}})
    path.unlink()


if __name__ == "__main__":
    main()
