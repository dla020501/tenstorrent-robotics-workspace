from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'decoder'))
from fit import prepare, fit, save_checkpoint

if __name__ == '__main__':
    torch.set_num_threads(8)
    root = Path('/data/s2/minseok/vla-jepa/single-task/state')
    initial = root/'initial'
    work = Path(__file__).parent
    if not (root/'inputs.pt').exists():
        prepare(root,initial)
    for backend in ('cpu','npu'):
        if not (root/backend/'model.safetensors').exists():
            delta = fit(root,work,backend)
            save_checkpoint(initial,root/backend,delta)
