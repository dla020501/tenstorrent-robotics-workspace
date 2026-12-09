from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import evaluate, VLAJEPA

if __name__ == '__main__':
    torch.set_num_threads(6)
    work = Path(__file__).parent
    root = Path('/data/s2/minseok/vla-jepa/single-task/decoder')
    for backend in ('cpu', 'npu', 'pretrain'):
        if (work / backend / 'summary.json').exists():
            continue
        weights = root.parent.parent/'VLA-JEPA-Pretrain-e946c3e5' if backend == 'pretrain' else root/backend
        with VLAJEPA.from_pretrained(variant='pretrain', weights_dir=str(weights)) as model:
            evaluate(model, work, backend)
