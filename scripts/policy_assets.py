"""Load the exact LeRobot policy version and public supplier files used by the experiments."""

import hashlib
import json
from pathlib import Path


def asset(repo, rev, path, sha, repo_type):
    from huggingface_hub import hf_hub_download

    local = Path(
        hf_hub_download(repo, path, repo_type=repo_type, revision=rev, token=False)
    )
    with local.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Downloaded content differs from the experiment: {path}")
    return local


def load_policy(repo, rev, config_sha, weights_sha, config_class, policy_class):
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from safetensors.torch import load_file

    config = json.loads(
        asset(repo, rev, "config.json", config_sha, "model").read_text()
    )
    config.pop("type")
    config.update(device="cpu", pretrained_backbone_weights=None)
    for name in ("input_features", "output_features"):
        config[name] = {
            k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
            for k, v in config[name].items()
        }
    config["normalization_mapping"] = {
        k: NormalizationMode(v) for k, v in config["normalization_mapping"].items()
    }
    policy = policy_class(config_class(**config))
    checkpoint = asset(repo, rev, "model.safetensors", weights_sha, "model")
    policy.load_state_dict(load_file(checkpoint), strict=True)
    return policy
