from pathlib import Path

import torch
from experiment import VLAJEPAReference, evaluate, resolve_tokenizer_dir

if __name__ == '__main__':
    torch.set_num_threads(8)
    root = Path('/data/s2/minseok/vla-jepa/single-task')
    model = VLAJEPAReference('pretrain', ckpt_dir=str(root / 'cpu'), qwen_dir=str(resolve_tokenizer_dir()))
    evaluate(model, Path(__file__).parent, 'cpu-reference')
