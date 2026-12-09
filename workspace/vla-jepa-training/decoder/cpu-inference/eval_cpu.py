from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment import VLAJEPAReference, evaluate, resolve_tokenizer_dir
import torch


def run_cpu(episodes,work,ckpt,variant):
    torch.set_num_threads(6)
    model = VLAJEPAReference(variant,ckpt_dir=ckpt,qwen_dir=str(resolve_tokenizer_dir()))
    evaluate(model,work,episodes)


if __name__ == '__main__':
    work = Path(__file__).parent
    ckpt = '/data/s2/minseok/vla-jepa/single-task/decoder/cpu'
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run_cpu,episodes,work,ckpt,'pretrain') for episodes in ('0-3','4-6','7-9')]
        for job in jobs:
            job.result()
