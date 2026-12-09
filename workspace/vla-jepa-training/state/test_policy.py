from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import evaluate,VLAJEPA

if __name__ == '__main__':
    torch.set_num_threads(6)
    area = Path('/data/s2/minseok/vla-jepa/single-task/state')
    for condition in ('initial','cpu','npu'):
        work = Path(__file__).parent
        if (work/condition/'summary.json').exists():
            continue
        if not (area/condition/'model.safetensors').is_file():
            break
        with VLAJEPA.from_pretrained(variant='libero',weights_dir=str(area/condition)) as model:
            evaluate(model,work,condition)
