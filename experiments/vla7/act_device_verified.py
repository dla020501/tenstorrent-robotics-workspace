"""Pure TTNN training of the ACT output projection. Frozen features and batches are shared with act_corpus.py."""
import json,time,torch
from pathlib import Path
from torch import nn
from tt_smolvla.tt_backend import TTBackend
root=Path(__file__).parent.resolve();out=Path('/workspace/workspace/outputs/vla7/act_device_optimizer_verified.json')
torch.set_num_threads(3);train,val=torch.load(root/'generated/act_corpus_features.pt',weights_only=True)
torch.manual_seed(82);head=nn.Linear(512,14);initial=torch.zeros(544,32)
initial[:512,:14]=head.weight.detach().T;initial[512,:14]=head.bias.detach()
be=TTBackend(device_ids=[0]);tt=be.tt
def upload(x):return tt.from_torch(x.contiguous(),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=be.device)
def download(x):return tt.to_torch(x).float()
def mm(a,b):return tt.matmul(a,b,dtype=tt.float32,compute_kernel_config=be.config)
def pack(x):
    packed=torch.zeros(len(x),544);packed[:,:512]=x;packed[:,512]=1
    return packed
def targets(y):
    packed=torch.zeros(len(y),32);packed[:,:14]=y;return packed
def extract(a):return {'weight':a[:512,:14].T.contiguous(),'bias':a[512,:14].clone()}
def l1(a):
    w=extract(a);x,y=val
    return sum((torch.nn.functional.linear(xx,w['weight'],w['bias'])-yy).abs().sum().item() for xx,yy in zip(x.split(512),y.split(512)))/y.numel()
w=upload(initial);m=upload(torch.zeros_like(initial));v=upload(torch.zeros_like(initial))
rng=torch.Generator().manual_seed(12)
rec={'scope':'Pure device FP32 AdamW (parameters, L1 subgradient, bias gradient and both moments stored and updated on TTNN). Constant feature input with appended 1 represents bias. Only minibatch assembly, scalar coefficients and held-out readout on host. Same initialization, features, demonstration ground truth and minibatch indices as act_corpus.py. Frozen policy feature extractor on CPU.','parameters':7182,'validation_l1':{'0':l1(initial)},'completed_updates':0,'elapsed_seconds':{}}
def save():out.write_text(json.dumps(rec,indent=2))
save();start=time.monotonic()
try:
    for step in range(1,1201):
        ix=torch.randint(len(train[0]),(512,),generator=rng)
        x=upload(pack(train[0][ix]));y=upload(targets(train[1][ix]))
        diff=tt.subtract(mm(x,w),y)
        if step==1:print('after forward',float(download(diff).abs().mean()),flush=True)
        signs=tt.sign(diff)
        if step==1:print('after sign',float(download(signs).abs().mean()),flush=True)
        xt=tt.transpose(x,0,1)
        if step==1:print('after transpose',float(download(xt).abs().mean()),flush=True)
        grad=tt.multiply(mm(xt,signs),1/(512*14))
        if step==1:print('after gradient',float(download(grad).abs().mean()),flush=True)
        m=tt.add(tt.multiply(m,.9),tt.multiply(grad,.1))
        v=tt.add(tt.multiply(v,.999),tt.multiply(tt.multiply(grad,grad),.001))
        if step==1:print('after moments',float(download(v).abs().mean()),flush=True)
        denominator=tt.add(tt.sqrt(tt.multiply(v,1/(1-.999**step))),1e-8)
        if step==1:print('after denominator',float(download(denominator).abs().mean()),flush=True)
        direction=tt.multiply(m,tt.reciprocal(denominator))
        w=tt.subtract(tt.multiply(w,1-1e-3*.01),tt.multiply(direction,1e-3/(1-.9**step)))
        if step in (1,100,400,1200):
            raw=download(w)
            if not torch.isfinite(raw).all():raise FloatingPointError('nonfinite updated weight at '+str(step))
            rec['validation_l1'][str(step)]=l1(raw);rec['completed_updates']=step;rec['elapsed_seconds'][str(step)]=time.monotonic()-start
            if step==1:
                opt=torch.optim.AdamW(head.parameters(),lr=.001);opt.zero_grad()
                loss=torch.nn.functional.l1_loss(head(train[0][ix]),train[1][ix]);loss.backward();opt.step()
                rec['first_step_max_weight_diff_from_pytorch']=max((head.state_dict()[k]-a).abs().max().item() for k,a in extract(raw).items())
                rec['first_minibatch_l1_device']=download(tt.sum(tt.abs(diff))).reshape(-1)[0].item()/(512*14)
                rec['first_minibatch_l1_cpu']=loss.item()
            save();print(step,rec['validation_l1'][str(step)],flush=True)
    torch.save(extract(download(w)),root/'generated/act_device_trained.pt')
except Exception as e:
    rec['error']=str(e).split('backtrace:')[0];save();raise
finally:be.close()
