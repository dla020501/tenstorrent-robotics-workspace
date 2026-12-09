"""Two matched official ACT CVAE/L1 SGD updates, with original LayerNorm and isolated convolution changes."""
import argparse,os,sys,time,json
from pathlib import Path
from unittest.mock import patch
import torch,torch_xla,pydantic
from torch_xla.debug import metrics
R=Path(__file__).resolve().parent
S=Path(os.getenv('ACT_STUDY','/data/s2/minseok/vla7'))
sys.path[:0]=[str(S/'src/lerobot033/src'),str(S/'smolvision'),str(S/'robotpy'),str(S/'py')]
sys.path.extend(['/workspace/workspace/.venv/lib/python3.12/site-packages','/data/s2/minseok/vla-jepa/bundle-runtime/opt/tt-venv/lib/python3.12/site-packages'])
from safetensors.torch import load_file
from lerobot.policies.act.modeling_act import ACTPolicy,ACTConfig
from lerobot.configs.types import PolicyFeature,FeatureType,NormalizationMode
from target_grad import install

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['projection','pointwise','allconv']);p.add_argument('backend',choices=['cpu','tt']);a=p.parse_args()
    torch.set_num_threads(2);torch.autograd.set_multithreading_enabled(False)
    ck=S/'downloads/act_aloha_sim_transfer_cube_human'
    cfg=json.loads((ck/'config.json').read_text());cfg.pop('type');cfg.update(device='cpu',pretrained_backbone_weights=None)
    for k in ['input_features','output_features']:cfg[k]={j:PolicyFeature(FeatureType(v['type']),tuple(v['shape'])) for j,v in cfg[k].items()}
    cfg['normalization_mapping']={k:NormalizationMode(v) for k,v in cfg['normalization_mapping'].items()};model=ACTPolicy(ACTConfig(**cfg));sd=load_file(ck/'model.safetensors');model.load_state_dict(sd)
    data=torch.load(S/'generated/act_train_inputs.pt',weights_only=True)
    label=a.backend+('_saved' if os.getenv('ACT_SAVE_CHECKPOINT')=='1' else '')
    out=R/'pilots'/a.mode/(label+'.json');out.parent.mkdir(exist_ok=True,parents=True)
    options={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true','enable_const_eval':'false'}
    device=torch.device('cpu')
    if a.backend=='tt':
        torch_xla.set_custom_compile_options(options);device=torch_xla.device()
    layers=install(model,a.mode) if a.backend=='tt' else []
    report=dict(mode=a.mode,backend=a.backend,physical_chip=os.getenv('TT_VISIBLE_DEVICES') if a.backend=='tt' else None,compile_options=options if a.backend=='tt' else {},parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),native_layernorm_names=[n for n,v in model.named_modules() if isinstance(v,torch.nn.LayerNorm)],rewritten_layers=layers,train_losses=[],heldout_losses=[],updates=[],all_fp32_weights=all(v.dtype==torch.float32 for v in model.parameters()),stage=None)
    def save(stage=None):
        if stage is not None:report['stage']=stage
        out.write_text(json.dumps(report,indent=2)+'\n')
    def run(i):
        def noise(x,*args,**kw):return torch.randn(x.shape,dtype=x.dtype,generator=torch.Generator().manual_seed(310+i)).to(x.device)
        with patch('torch.randn_like',side_effect=noise):return model(dict(batch[i]))[0]
    model.train()
    for layer in model.modules():
        if isinstance(layer,torch.nn.Dropout):layer.eval()
        if isinstance(layer,torch.nn.MultiheadAttention):layer.dropout=0.
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
    model.to(device);batch=[{k:v.to(device) for k,v in b.items()} for b in data];opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=1e-5,foreach=False)
    save('heldout_before')
    try:
        with torch.no_grad():report['heldout_losses'].append(float(run(2).detach().cpu()))
        for i in range(2):
            opt.zero_grad(set_to_none=True);save(f'forward_step{i+1}');l=run(i);report['train_losses'].append(float(l.detach().cpu()));save(f'backward_step{i+1}')
            l.backward();save(f'optimizer_and_sync_step{i+1}');opt.step()
            if a.backend=='tt':torch_xla.sync(wait=True)
            save(f'validate_step{i+1}')
            with torch.no_grad():report['heldout_losses'].append(float(run(2).detach().cpu()))
            nw=ng=used=changed=0;wg=0.
            for name,v in model.named_parameters():
                if not v.requires_grad:continue
                w=v.detach().cpu();nw+=int((~w.isfinite()).sum());changed+=int((w!=sd[name]).sum());wg+=float(((w-sd[name]).float().square()).sum())
                if v.grad is not None:
                    g=v.grad.detach().cpu();ng+=int((~g.isfinite()).sum());used+=g.numel()
            report['updates'].append(dict(step=i+1,nonfinite_weights=nw,nonfinite_gradients=ng,parameters_with_gradient=used,changed_weights=changed,parameter_l2_delta=(wg**.5)));save()
            print(a.mode,a.backend,i,report['updates'][-1],flush=True)
            if nw or ng:raise ArithmeticError('nonfinite state')
        if os.getenv('ACT_SAVE_CHECKPOINT')=='1':
            import hashlib
            target=out.parent/(a.backend+'.pt')
            state={n:t.detach().cpu() for n,t in model.state_dict().items()}
            tmp=target.with_suffix('.pt.tmp');torch.save(state,tmp);tmp.replace(target)
            with target.open('rb') as fh: report['checkpoint_sha256']=hashlib.file_digest(fh,'sha256').hexdigest()
        report['success']=True;save('complete')
    except Exception as e:
        import traceback;traceback.print_exc();report['success']=False;report['error']=repr(e);save()
    finally:
        if a.backend=='tt':report['runtime_fallback']=metrics.executed_fallback_ops()
        save()
if __name__=='__main__':main()
