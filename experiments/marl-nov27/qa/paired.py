"""Join the four measured rollout arms by protocol, seed, slot and exact initial-state hash."""
import csv
import json
import math
import sys
from pathlib import Path

def summarize(episodes):
    groups={}
    for e in episodes:
        ckpt,actor=e['train'],e['eval']
        if ckpt not in ['cpu','tt'] or actor not in ['cpu','tt']:
            continue
        key=(e['seed'],e.get('slot'))
        arm=groups.setdefault(e['protocol'],{}).setdefault((ckpt,actor),{})
        assert key not in arm,(e['protocol'],ckpt,actor,key)
        arm[key]=e
    out={}
    comparisons=[('CPU 가중치 · 평가 장치 변경',('cpu','cpu'),('cpu','tt')),
                 ('NPU 가중치 · 평가 장치 변경',('tt','cpu'),('tt','tt')),
                 ('CPU 평가 · 학습 장치 변경',('cpu','cpu'),('tt','cpu')),
                 ('NPU 평가 · 학습 장치 변경',('cpu','tt'),('tt','tt'))]
    for group,arms in groups.items():
        if len(arms)!=4:
            continue
        rows={}
        matched=set(arms['cpu','cpu'])
        hashes=[arms['cpu','cpu'][s]['initial_hash'] for s in matched]
        assert all(hashes) and len(set(hashes))==len(matched),group
        for name,left,right in comparisons:
            assert matched==set(arms[left])==set(arms[right]),(group,name)
            cells=[0,0,0,0]
            for s in sorted(matched):
                a,b=arms[left][s],arms[right][s]
                assert a['initial_hash']==b['initial_hash']
                assert isinstance(a['success'],bool) and isinstance(b['success'],bool)
                cells[(1-int(a['success']))*2+1-int(b['success'])]+=1
            both,first,second,neither=cells
            n=first+second
            p=min(1,2*sum(math.comb(n,i) for i in range(min(first,second)+1))/2**n)
            rows[name]=dict(left='/'.join(left),right='/'.join(right),n=len(matched),both=both,first_only=first,second_only=second,neither=neither,
                            difference_pp=(second-first)*100/len(matched),mcnemar_exact_two_sided_p=p)
        out[group]=rows
    return out

if __name__=='__main__':
    rows=json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(summarize(rows),ensure_ascii=False,indent=2))
