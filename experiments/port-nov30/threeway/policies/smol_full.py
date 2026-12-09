"""Run the original LeRobot SmolVLAPolicy.forward and .backward on fixed real author-shaped inputs; tensors are the sole device switch."""
import sys,os,json,traceback,hashlib
from pathlib import Path
import torch
D=Path(__file__).resolve().parent;reg=Path('/data/s2/minseok/port-nov30/expert')
arm=sys.argv[1]
report={'arm':arm,'model':'SmolVLA', 'scope':'LeRobot full SmolVLAPolicy policy forward on the existing trained step_001000 checkpoint and fixed LIBERO Spatial input; backward to final projection (one head trainable); the CPU and native arms preserve original source.'}
try:
    # Native Torch/PJRT come from the forge wheel. Pure-python policy,
    # checkpoint and rotations are imported from the installed policy environment.
    import torch_xla
    from torch_xla.debug.metrics import executed_fallback_ops
    sys.path.insert(0,'/workspace/workspace/third_party/lerobot/src');sys.path.append('/workspace/workspace/.venv/lib/python3.12/site-packages')
    src=reg/'smol_matched.py'
    text=src.read_text().split('res=dict(scope=')[0].replace("head=TTLinear(model.model.action_out_proj,backend)","head=model.model.action_out_proj").replace("[(8,24),(9,48),(46,32)]","[(8,24)]")
    g={'__file__':str(src)};exec(compile(text,str(src),'exec'),g)
    torch.manual_seed(80);mod=g['model'];mod.train();head=mod.model.action_out_proj
    assert isinstance(head,torch.nn.Linear) and not hasattr(head,'backend')
    if arm=='port':
        from vector_backend import TTLinear
        from smol_head import HeadBackend
        head=TTLinear(head,HeadBackend());mod.model.action_out_proj=head
        report['scope']+=' Hybrid comparison: full original policy call on CPU, last action_out_proj forward and weight/cotangent contractions via actual PCIe x8 NPU (CPU SGD/bias).'

    if arm in ('native-mask-fix','cpu-mask-fix'):
        original_cumsum=torch.cumsum
        def integer_boolean_prefix(x,*args,**kwargs):
            if x.dtype==torch.bool:
                x=x.to(torch.int64)
            return original_cumsum(x,*args,**kwargs)
        torch.cumsum=integer_boolean_prefix
        report['customization']='Cast boolean cumsum input explicitly to int64, matching CPU dtype promotion, before author subtracts one for position_ids.'
    device=torch.device('cpu') if arm in ('cpu','port','cpu-mask-fix') else torch_xla.device()
    batch=g['sample'][0];n=g['noise'](30);t=torch.tensor([.2],dtype=torch.float32)
    report['input']={k:{'sha':hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest(),'size':list(v.shape)} for k,v in batch.items() if isinstance(v,torch.Tensor)}
    batch={k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
    report['stage']='move full model';mod.to(device);report['stage']='original full forward';loss=mod.forward(dict(batch),noise=n.to(device),time=t.to(device))[0]
    report['loss']=float(loss.detach().cpu());report['stage']='full backward to final projection';loss.backward();gr=head.weight.grad.detach().cpu().clone()
    report['grad_l2']=float(gr.norm());report['stage']='SGD update';opt=torch.optim.SGD(head.parameters(),lr=.0001,foreach=False);opt.step();w=head.weight.detach().cpu()
    report['updated_weight_norm']=float(w.norm());report['status']='completed'
except Exception as ex:
    report.update(status='error',exception=type(ex).__name__,message=str(ex)[:1700]);traceback.print_exc()
if arm=='port' and 'head' in locals() and hasattr(head,'backend'):
    report['head_device_calls']=dict(head.backend.counts)
if (arm.startswith('native') or arm=='port') and 'device' in locals():
    from linkcheck import check
    try:report.update(pcie=check(),fallback=executed_fallback_ops())
    except Exception as ex:report['pcie_error']=str(ex)
(D/'results'/f'smol-full-{arm}.json').write_text(json.dumps(report,indent=2));print(report)
