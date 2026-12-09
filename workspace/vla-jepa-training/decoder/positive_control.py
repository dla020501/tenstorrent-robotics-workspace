from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import evaluate,VLAJEPA

if __name__ == '__main__':
    torch.set_num_threads(6)
    weights = '/data/s2/minseok/vla-jepa/VLA-JEPA-LIBERO-735d9f69'
    with VLAJEPA.from_pretrained(variant='libero',weights_dir=weights) as model:
        evaluate(model,Path(__file__).parent,'public-libero')
