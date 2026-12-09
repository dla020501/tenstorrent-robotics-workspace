"""Image + instruction + proprioception -> one 24 x 20 RDT2-FM action chunk."""

import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from npu import ActionExpert, TensorOps
from vlm import VisionLanguageEncoder, prepare_observation


def read_expert(folder):
    cfg = json.loads((folder / "config.json").read_text())
    weights = torch.load(folder / "pytorch_model.bin", mmap=True, weights_only=True, map_location="cpu")
    return cfg, weights


class RDT2FM:
    def __init__(self, device, checkpoint_dir):
        folder = Path(checkpoint_dir)
        self.processor = AutoProcessor.from_pretrained(
            folder / "processor", padding_side="left", use_fast=True
        )
        qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            folder / "vlm",
            torch_dtype=torch.float32,
            attn_implementation="sdpa",
        ).eval()
        ops = TensorOps(device)
        self.encoder = VisionLanguageEncoder(ops, qwen)
        cfg, weights = read_expert(folder / "fm")
        self.expert = ActionExpert(ops, weights, cfg)
        with torch.serialization.safe_globals([nn.ParameterDict, set]):
            normalizer = torch.load(folder / "normalizer.pt", weights_only=True, map_location="cpu")
        self.scale = normalizer["action"]["scale"].detach()
        self.offset = normalizer["action"]["offset"].detach()

    @torch.inference_mode()
    def predict_action(self, left, right, instruction, state, noise=None):
        """Two ordered PIL RGB views, instruction, 20-D proprioception, optional initial noise."""
        inputs = prepare_observation(self.processor, left, right, instruction)
        cfg = self.expert.config
        state = torch.as_tensor(state, dtype=torch.float32).reshape(1, 1, cfg["state_dim"])
        if noise is None:
            noise = torch.randn(1, cfg["pred_horizon"], cfg["action_dim"])
        cache = self.encoder.encode(inputs, cfg["selected_layers"])
        action = self.expert.predict_action(state, noise, cache, inputs.attention_mask.bool())
        return (action[0] - self.offset) / self.scale
