"""Read the authors' trusted OpenRL checkpoint and run its serialized actor/critic MLPs."""
from pathlib import Path
import os
import pickle
import torch
from torch import nn

UPSTREAM = Path(os.environ.get("MAPUSH_ROOT", "/workspace/workspace/MAPush"))
WEIGHTS = UPSTREAM / "results/10-15-23_cuboid/checkpoints/rl_model_100000000_steps/module.pt"


class SavedModule(nn.Module):
    """Container for tensor state; execution below uses the checkpoint's actual torch layers."""


class SavedSetting:
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __setstate__(self, data):
        if isinstance(data, dict):
            self.__dict__.update(data)


class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("openrl.modules.networks.") or name == "ValueNorm":
            return SavedModule
        if module.startswith(("openrl.", "gym.", "jsonargparse.", "isaacgym.")):
            return SavedSetting
        return super().find_class(module, name)


class CheckpointReader:
    Unpickler = ModelUnpickler
    load = pickle.load


def load_raw(path=WEIGHTS):
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=CheckpointReader)


class Policy(nn.Module):
    def __init__(self, checkpoint=WEIGHTS, backend=None):
        super().__init__()
        raw = load_raw(checkpoint)
        self.actor, self.critic = raw.models["policy"], raw.models["critic"]
        self.backend = backend
        if backend is not None:
            from tt_backend import TTLinear
            for name, layer in list(self.named_modules()):
                if isinstance(layer, nn.Linear):
                    self.set_submodule(name, TTLinear(layer, backend))

    def features(self, obs, net):
        base = net.base
        x = base.feature_norm(obs) if base._use_feature_normalization else obs
        x = base.mlp.fc1(x)
        for index in range(base.mlp._layer_N - 1):
            x = base.mlp.fc2[index](x)
        return base.mlp.fc3(x)

    def mean(self, obs):
        return self.actor.act.action_out.fc_mean(self.features(obs, self.actor))

    def distribution(self, obs):
        mean = self.mean(obs)
        logstd = self.actor.act.action_out.logstd._bias.reshape(-1)
        return torch.distributions.Normal(mean, logstd.exp().expand_as(mean))

    def value(self, obs):
        return self.critic.v_out(self.features(obs, self.critic)).squeeze(-1)


if __name__ == "__main__":
    raw = load_raw()
    print(raw.__dict__.keys(), raw.models.keys())
    print(raw.models)
    print(vars(raw.cfg) if hasattr(raw,'cfg') else '')
