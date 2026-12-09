"""Record live input/weight pairs from a single immutable real demonstration; run CPU repeats to quantify host replay variability."""
from pathlib import Path
p=Path(__file__).with_name('residual_policy.py')
source=p.read_text().split('frozen_action=action')[0]
source=source.replace('port=14600+','port=14700+').replace("stem=f'{arch}-{ts}'","stem=f'{arch}-probe-{ts}'").replace('p=Projection()','p=Projection();p.record=[]').replace('self.last_features=x.clone()','self.last_features=x.clone();self.record.append((x.clone(),w.clone()))')
exec(compile(source,str(p),'exec'))
try:
    cpu=[]
    first=None
    for rep in range(2):
        client._episode=1;client._step=2;p.record.clear()
        cpu.append(action(*samples[2][:4]).astype('float32'))
        if rep==0:first=list(p.record)
    pair=torch.stack([torch.from_numpy(x) for x in cpu])
    torch.save(dict(pairs=first,cpu_repeat=pair),root/'generated'/f'{arch}_real_inputs.pt')
    print('cpu_pair_max',float((pair[0]-pair[1]).abs().max()),'layers',len(first))
finally:srv.terminate();srv.wait()
