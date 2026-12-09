from mapush_sim import *
from mapush_policy import Policy
torch.set_num_threads(1)
env=MapushEnv()
pi=Policy()
for seed in range(8):
    ob=env.reset(seed)
    box=env.state()['box']
    for i in range(1000):
        ob,r,d,info=env.step(pi.mean(torch.tensor(ob)).detach().numpy())
        if d:break
    print(seed,info, env.state()['box']-box, flush=True)
env.close()
