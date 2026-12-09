from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment import evaluate,VLAJEPA

if __name__ == '__main__':
    torch.set_num_threads(6)
    area=Path('/data/s2/minseok/vla-jepa/single-task/state/encoder')
    work=Path(__file__).parent
    for backend in ('cpu','npu'):
        if (work/backend/'summary.json').exists():
            continue
        with VLAJEPA.from_pretrained(variant='libero',weights_dir=str(area/backend)) as model:
            evaluate(model,work,backend)
