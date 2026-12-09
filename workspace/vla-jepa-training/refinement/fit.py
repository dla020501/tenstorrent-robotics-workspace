from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import prepare, train, save_checkpoint

if __name__ == '__main__':
    torch.set_num_threads(8)
    work = Path(__file__).parent
    root = Path('/data/s2/minseok/vla-jepa/single-task/refinement')
    initial = root.parent.parent / 'VLA-JEPA-Pretrain-e946c3e5'
    assert len(list(root.glob('demo_*.features'))) == 42
    if not (root / 'training.pt').exists():
        prepare(root, initial)
    for backend in ('cpu', 'npu'):
        if not (root / backend / 'model.safetensors').exists():
            delta = train(root, backend, work)
            save_checkpoint(initial, root / backend, delta)
