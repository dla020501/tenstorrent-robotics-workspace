from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'decoder'/'cpu-inference'))
from eval_cpu import run_cpu

if __name__ == '__main__':
    work = Path(__file__).parent
    ckpt = '/data/s2/minseok/vla-jepa/single-task/state/cpu'
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run_cpu,episodes,work,ckpt,'libero') for episodes in ('0-3','4-6','7-9')]
        for job in jobs:
            job.result()
