from pathlib import Path
import json,os,time,torch,torch_xla,torch_xla.debug.metrics as metrics
r=Path(__file__).resolve().parent
out=Path('/workspace/workspace/outputs/vla7/act_native.json')
torch.set_num_threads(2)
m=torch.jit.load(str(r/'generated/act_inference.pt')).eval()
inp,y=torch.load(r/'generated/act_io.pt',weights_only=True)
res=dict(input=[list(t.shape) for t in inp],reference_shape=list(y.shape),reference_nonfinite=int((~y.isfinite()).sum()),torch=torch.__version__,torch_xla=torch_xla.__version__,parameters=sum(p.numel() for p in m.parameters()),stage='device_setup')
def save():out.write_text(json.dumps(res,indent=2))
save()
try:
    d=torch_xla.device()
    torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
    metrics.clear_all()
    res['stage']='move_to_xla';save()
    m.to(d)
    res['stage']='model_forward';save()
    with torch.no_grad(): pred=m(*(v.to(d) for v in inp))
    res['stage']='sync';save()
    torch_xla.sync(wait=True)
    p=pred.cpu()
    res.update(stage='completed',nonfinite=int((~p.isfinite()).sum()),mae=float((p-y).abs().mean()),maxabs=float((p-y).abs().max()),aten_fallbacks={k:metrics.counter_value(k) for k in metrics.counter_names() if k.startswith('aten::')})
except Exception as e:
    res['error']=repr(e)[:4000];raise
finally:save()
