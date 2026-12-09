"""Load the released OpenRL modules on a CPU without importing the Isaac GPU plugin."""
from pathlib import Path
import pickle

import torch


class EngineSetting:
    def __setstate__(self, value):
        self.value = value


class ConfigUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'isaacgym._bindings.linux-x86_64.gym_38' and name == 'SimType':
            return EngineSetting
        return super().find_class(module, name)


class CheckpointPickle:
    Unpickler = ConfigUnpickler
    load = pickle.load


def load_checkpoint(path):
    model = torch.load(path, map_location='cpu', pickle_module=CheckpointPickle, weights_only=False)
    model.device = torch.device('cpu')
    for net in model.models.values():
        net.eval()
        for layer in net.modules():
            if hasattr(layer, 'tpdv'):
                layer.tpdv = dict(dtype=torch.float32, device=torch.device('cpu'))
    return model


if __name__ == '__main__':
    base=Path('/workspace/workspace/MAPush')
    for filepath in ('resources/goals_net/example.pt','resources/command_nets/1.2x1.2.pt'):
        model=load_checkpoint(base/filepath)
        print(filepath,model.models)
        print(model.models['policy'].state_dict().keys())
