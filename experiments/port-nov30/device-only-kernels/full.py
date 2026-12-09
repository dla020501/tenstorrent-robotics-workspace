"""Replay first ACT training forward before any parameter update, same batch, weights and fixed posterior noise."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import torch
import torch_xla
from torch_xla.debug.metrics import executed_fallback_ops
from linkcheck import check
import act_reference as p
from act_norm import patch as replace_norm
folder=Path(__file__).resolve().parent
torch.set_num_threads(4)
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
dev=torch_xla.device()
path=p.root/'downloads/act_aloha_sim_transfer_cube_human'
batch=torch.load(p.root/'generated/act_train_inputs.pt',weights_only=True)[0]
out={'train_updates':0,'input_source':json.loads((folder/'inputs/source.json').read_text()),'device_before':check(),'values':{}}
for label,device in [('cpu_original','cpu'),('npu_original',dev),('npu_port_all_norm',dev)]:
    model=p.configured(path)
    replaced=replace_norm(model) if label=='npu_port_all_norm' else []
    model.to(device)
    with patch('torch.randn_like',side_effect=p.fixed_noise):
        loss,parts=model({k:v.to(device) for k,v in batch.items()})
    row={'loss':p.scalar(loss.detach().cpu()),'parts':{k:p.scalar(v) for k,v in parts.items()},'norm_layers_replaced':len(replaced)}
    out['values'][label]=row;print(label,row,flush=True)
    out['torch_xla_reported_fallback_operations']=executed_fallback_ops()
    out['device_after']=check()
    (folder/'results/full.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    del model,loss,parts
