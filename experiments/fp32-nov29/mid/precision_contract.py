"""Explicit FP32 policy arithmetic and a FP32 host ledger for the counterpart comparisons."""
import numpy as np
import torch

def fp32(t, label):
    if t.dtype != torch.float32:
        raise TypeError(f'{label} is {t.dtype}, expected torch.float32')
    return t

def metric(a,b):
    a=fp32(a,'first').detach().cpu().flatten()
    b=fp32(b,'second').detach().cpu().flatten()
    assert a.shape==b.shape
    valid=torch.isfinite(a)&torch.isfinite(b)
    nonfinite=int((~valid).sum())
    if not valid.any():
        return dict(mae=None,rmse=None,max_abs=None,cosine=None,all_finite=False,nonfinite=nonfinite,accumulator='float32')
    x=a[valid];y=b[valid];d=x-y
    values=dict(mae=d.abs().mean(),rmse=d.square().mean().sqrt(),max_abs=d.abs().max(),cosine=torch.nn.functional.cosine_similarity(x,y,dim=0))
    return {**{k:fp32(v,k).item() for k,v in values.items()},'all_finite':not nonfinite,'nonfinite':nonfinite,'accumulator':'float32'}

class ActionLedger:
    def __init__(self):
        self.count=0
        self.sums=np.zeros(2,dtype=np.float32)
        self.maxima=np.zeros(2,dtype=np.float32)
        self.rows=[]
    def update(self,reference,actual):
        assert actual.dtype==reference.dtype==np.float32 and actual.shape==reference.shape
        raw=np.abs(np.subtract(actual,reference,dtype=np.float32))
        def command(x):
            return np.clip(x*np.float32(.5),np.float32(-1),np.float32(1))*np.float32(.5)
        command_delta=np.abs(command(actual)-command(reference))
        assert raw.dtype==command_delta.dtype==np.float32 and np.isfinite(raw).all() and np.isfinite(command_delta).all()
        current=np.array([raw.sum(dtype=np.float32),command_delta.sum(dtype=np.float32)],dtype=np.float32)
        maxima=np.array([raw.max(),command_delta.max()],dtype=np.float32)
        np.add(self.sums,current,out=self.sums)
        np.maximum(self.maxima,maxima,out=self.maxima)
        self.count+=actual.size
        self.rows.append((len(self.rows)+1,actual.size,*current,*maxima))
    def report(self):
        assert self.sums.dtype==self.maxima.dtype==np.float32
        n=np.float32(self.count)
        assert int(n)==self.count
        result=self.sums/n
        assert result.dtype==np.float32
        return dict(action_components=self.count,accumulator='numpy.float32',count_type='exact integer; converted to float32 for the last division',
                    raw_mae=result[0].item(),command_mae=result[1].item(),raw_max=self.maxima[0].item(),command_max=self.maxima[1].item(),
                    sum_float32_uint32_bits=self.sums.view(np.uint32).tolist())
