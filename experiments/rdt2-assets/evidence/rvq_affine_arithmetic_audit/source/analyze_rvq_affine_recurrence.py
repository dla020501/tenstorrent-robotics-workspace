"""CPU-only candidate accumulation orders on captured original affine inputs.

Original Torch outputs remain the oracle. Float64 FMA modeling is only a
diagnostic; no candidate or mixed native boundary replaces a global gate.
"""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


def evaluate(products,bias,lanes,fused,early_bias,reduction):
    state=np.zeros((lanes,len(bias)),dtype=np.float32)
    if early_bias:state[0]=bias
    rounded=products.astype(np.float32)
    for i in range(len(products)):
        lane=i%lanes
        state[lane]=(state[lane].astype(np.float64)+products[i]).astype(np.float32) if fused else state[lane]+rounded[i]
    if reduction=='sequential':
        value=state[0]
        for i in range(1,lanes):value=value+state[i]
    else:
        while len(state)>1:
            state=state[::2]+state[1::2] if reduction=='adjacent_tree' else state[:len(state)//2]+state[len(state)//2:]
        value=state[0]
    return value if early_bias else value+bias


def operands(record,weight,bias):
    if record['kind']=='linear':
        x=record['input'].reshape(-1,weight.shape[-1]).numpy()
        w=weight.numpy();expected=record['output'].reshape(-1,weight.shape[0]).numpy()
    else:
        assert record['groups']==record['dilation']==1
        x=F.pad(record['input'],(record['padding'],record['padding'])).numpy()[0]
        rows=record['output'].shape[-1];stride=record['stride'];width=weight.shape[-1]
        patches=np.stack([x[:,p:p+stride*rows:stride] for p in range(width)],axis=-1)
        x=patches.transpose(1,0,2).reshape(rows,-1)
        selected=list(range(min(32,len(bias))))
        if len(bias)>1565:selected.append(1565)
        w=weight[selected].reshape(len(selected),-1).numpy();bias=bias[selected]
        expected=record['output'][0,selected].T.contiguous().numpy()
    products=np.ascontiguousarray((x.astype(np.float64)[:,None,:]*w.astype(np.float64)[None,:,:]).transpose(2,0,1).reshape(x.shape[-1],-1))
    biases=np.broadcast_to(bias.numpy()[None,:],expected.shape).reshape(-1).copy()
    return products,biases,expected.reshape(-1).copy()


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');root=base/'evidence/rvq_affine_arithmetic_audit'
    assert json.loads((root/'reference_result.json').read_text())['passed']
    data=torch.load(root/'reference.pt',weights_only=True,mmap=True);selected={}
    for record in data:
        if record['kind']=='linear':key=('linear',record['input'].shape[-1],record['output'].shape[-1])
        else:key=('conv',record['output'].shape[-1])
        if key not in selected or (record['kind']=='conv' and record['input'].shape[1]>selected[key]['input'].shape[1]):selected[key]=record
    records=[]
    checkpoint=base/'rvq/model.safetensors'
    with safe_open(checkpoint,framework='pt',device='cpu') as stream:
        for key,record in selected.items():
            weight=stream.get_tensor(record['name']+'.weight').float();bias=stream.get_tensor(record['name']+'.bias').float()
            products,biases,expected=operands(record,weight,bias);candidates=[]
            for lanes in [1,2,4,8,16,32]:
                for fused in [False,True]:
                    for early in [False,True]:
                        for reduction in ['sequential','adjacent_tree','halves_tree']:
                            value=evaluate(products,biases,lanes,fused,early,reduction)
                            candidates.append({'lanes':lanes,'fused':fused,'early_bias':early,'reduction':reduction,
                                'exact_values':int(np.sum(value.view(np.uint32)==expected.view(np.uint32))),
                                'maximum_absolute_error':float(np.max(np.abs(value-expected)))})
            candidates.sort(key=lambda r:(-r['exact_values'],r['maximum_absolute_error']))
            result={'key':list(key),'name':record['name'],'case':record['case'],'values':len(expected),'best_candidates':candidates[:8]}
            if record['kind']=='linear' and candidates[0]['exact_values']==len(expected):
                rule={k:candidates[0][k] for k in ['lanes','fused','early_bias','reduction']};checked=0;failures=[]
                for other in data:
                    if other['kind']!='linear' or (other['input'].shape[-1],other['output'].shape[-1])!=tuple(key[1:]):continue
                    w=stream.get_tensor(other['name']+'.weight').float();b=stream.get_tensor(other['name']+'.bias').float()
                    p,bb,e=operands(other,w,b);actual=evaluate(p,bb,**rule);equal=int(np.sum(actual.view(np.uint32)==e.view(np.uint32)));checked+=len(e)
                    if equal!=len(e):failures.append({'case':other['case'],'name':other['name'],'different_values':len(e)-equal})
                result['all_original_linear_inputs']={'rule':rule,'checked_values':checked,'failed_records':failures,'passed':not failures}
            records.append(result);print(json.dumps(result),flush=True)
            (root/'recurrence_result.json').write_text(json.dumps({'audit_completed':False,'records':records},indent=2)+'\n')
    paths=[Path(__file__),root/'reference.pt',root/'reference_result.json',checkpoint]
    report={'audit_completed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,'records':records,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    (root/'recurrence_result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
