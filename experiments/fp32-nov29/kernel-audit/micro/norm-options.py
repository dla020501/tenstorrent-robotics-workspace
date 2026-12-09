"""Compare the original compiled LayerNorm with PJRT constant evaluation disabled in a fresh process."""
import json
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
from unittest.mock import patch
import torch
import torch_xla

root=Path(__file__).resolve().parent
spec=spec_from_file_location('act_probe',root.parent/'act'/'act-kernel-probe.py')
probe=module_from_spec(spec)
spec.loader.exec_module(probe)

def main():
    torch.set_num_threads(4)
    options={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true','enable_const_eval':'false'}
    torch_xla.set_custom_compile_options(options|{'export_path':str(root/'ir-no-cache')})
    dev=torch_xla.device()
    x=4+torch.randn(102,1,512,generator=torch.Generator().manual_seed(310))
    w,b=torch.ones(512),torch.zeros(512)
    ref=torch.native_layer_norm(x,(512,),w,b,1e-5)[0]
    xx,ww,bb=x.to(dev),w.to(dev),b.to(dev)
    rows=[]
    for i in range(3):
        y,m,r=torch.native_layer_norm(xx,(512,),ww,bb,1e-5)
        torch_xla.sync(wait=True)
        val=y.cpu()
        rows.append(probe.errors(val,ref)|{'change':probe.errors(val,previous) if i else None})
        previous=val
    report={'options':options,'same_input_repeats':rows,'full_ACT_first_batch':[]}
    torch_xla.set_custom_compile_options(options)
    ckpt=probe.root/'downloads/act_aloha_sim_transfer_cube_human'
    m=probe.configured(ckpt).to(dev)
    batch=torch.load(probe.root/'generated/act_train_inputs.pt',weights_only=True)[0]
    for _ in range(3):
        with patch('torch.randn_like',side_effect=probe.fixed_noise):
            loss,parts=m({k:v.to(dev) for k,v in batch.items()})
        summary={k:probe.scalar(v) for k,v in parts.items()}|{'total':probe.scalar(loss.detach().cpu())}
        report['full_ACT_first_batch'].append(summary)
        (root/'norm-options.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print(summary,flush=True)
if __name__=='__main__':main()
