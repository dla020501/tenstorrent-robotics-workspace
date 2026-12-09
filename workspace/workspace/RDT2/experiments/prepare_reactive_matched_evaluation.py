"""Freeze evaluation noise in the exact successful CPU environment."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
from pathlib import Path
import torch
from models.rdt_runner import RDTRunner


def main():
    assert torch.__version__=='2.7.1+cpu'
    torch.set_num_threads(8)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    target=root/'evaluation_inputs.pt';assert not target.exists()
    cfg=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {key:cfg[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=torch.float32)
    torch.manual_seed(2026110837)
    heldout=[]
    for _ in range(70):
        flow=torch.randn((1,24,20));time=model.sample_timesteps(1,torch.device('cpu'))
        heldout.append({'flow_noise':flow,'timestep':time,'sampling_noise':torch.randn((1,24,20))})
    bank={str(seed):[torch.randn((1,24,20),generator=torch.Generator().manual_seed(20261108+seed*1000+query))
                   for query in range(25)] for seed in [41,53,67,1201,1213,1217,1223,1229]}
    prior=torch.load(root.parent/'native_cpu_weights_20261108/cpu_noise_bank.pt',weights_only=True)
    assert all(torch.equal(value,bank[seed][query]) for seed,values in prior.items() for query,value in enumerate(values))
    torch.save({'heldout':heldout,'rollout_noise':bank},target)
    (root/'evaluation_registration.json').write_text(json.dumps({'scope':__doc__,
        'historical_rollout_noise_bitwise_verified':True,'heldout_records':70,
        'primary_seed':53,'development_seeds':[41,53,67],'previously_registered_final_seeds':[1201,1213,1217,1223,1229],
        'native_arms':['CPU250 weights / NPU mixed precision inference','NPU250 weights / NPU mixed precision inference'],
        'cpu_arms':['CPU250 historical baseline','NPU250 weights / CPU BF16 autocast inference'],
        'primary_comparison':'Same development seed53; report reused scene and every failed trial; no generalization claim',
        'training_scope':'All trainable FM computation on NPU, identical frozen CPU Qwen features; native frozen-conditioner training is not tested'},indent=2)+'\n')
    print('Evaluation inputs frozen; historical noise bitwise verified',flush=True)


if __name__=='__main__':main()
