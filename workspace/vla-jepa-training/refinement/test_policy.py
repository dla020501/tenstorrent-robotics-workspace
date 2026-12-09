from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import evaluate, VLAJEPA

if __name__ == '__main__':
    torch.set_num_threads(6)
    work = Path(__file__).parent
    root = Path('/data/s2/minseok/vla-jepa/single-task/refinement')
    for backend in ('cpu', 'npu'):
        if (work / backend / 'summary.json').exists():
            continue
        with VLAJEPA.from_pretrained(variant='pretrain', weights_dir=str(root/backend)) as model:
            evaluate(model, work, backend)
