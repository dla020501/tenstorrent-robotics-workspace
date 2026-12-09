"""Select trained policy independently of the conditional action evaluator; physics stays on CPU."""
import sys,torch
from precision_contract import fp32
from resident_ppo import ROOT,Engine,setup,save
from native_experiment import native_eval
class Evaluator:
    def __init__(self,trainer,backend):
        self.engine=Engine(backend)
        self.model=setup(self.engine)
        if trainer!='original':
            self.model.load_state_dict(torch.load(ROOT/'data'/f'{trainer}-trained.pt',weights_only=True))
    @torch.no_grad()
    def mean(self,obs):
        a=fp32(self.model.mean(fp32(obs,"observation").to(self.engine.device)),"action");self.engine.sync()
        return a.detach().cpu()

def main(trainer,backend):
    pi=Evaluator(trainer,backend)
    rows=native_eval(pi,trainer,backend)
    save(f'eval-{trainer}-{backend}.json',dict(n=len(rows),success=sum(r['success'] for r in rows),episodes=rows,backend=pi.engine.counters()))

if __name__=='__main__':main(*sys.argv[1:])
