"""Four preselected full physics recordings from each 300-env evaluator run."""
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time,json
import torch
from mapush_sim import MapushEnv
from render_native import render_rows

def run(tag):
    root=Path(__file__).resolve().parent
    doc=root/'author_runs'/f'{tag}.json'
    while not doc.exists():time.sleep(2)
    rows=[r for r in json.loads(doc.read_text())['rows'] if 'trajectory' in r]
    torch.set_num_threads(1)
    vis=MapushEnv()
    vis.reset(0)
    names=[f"{leg}_{joint}_joint" for leg in ("FL","FR","RL","RR") for joint in ('hip','thigh','calf')]
    render_rows(root,vis,names,rows)
    vis.close()

if __name__=='__main__':
    tags=['author-cpu-seed0','author-tt-seed0','author-cpu-seed1','author-tt-seed1','author-cpu-unpartitioned-seed1']
    with ProcessPoolExecutor(max_workers=5,mp_context=get_context('spawn')) as pool:list(pool.map(run,tags))
