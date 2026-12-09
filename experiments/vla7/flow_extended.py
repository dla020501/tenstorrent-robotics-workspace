from flow_trial import *
import random,time
mode=sys.argv[1];updates=128
torch.set_num_threads(4);be.enabled=mode=='tt';m=make()
ep_starts=np.r_[0,ends[:-1]]
possible=np.concatenate([np.arange(a,b-3) for a,b in zip(ep_starts[:-1],ends[:-1])])
rng=np.random.default_rng(2718)
indices=rng.choice(possible,size=(updates,4),replace=True)
def batch(positions):
    ds=[getbatch(int(t)) for t in positions]
    return {'action':torch.cat([row['action'] for row in ds]),'obs':{key:torch.cat([row['obs'][key] for row in ds]) for key in ds[0]['obs']}}
validation=[batch(np.arange(ends[-2]+i,ends[-2]+i+4)) for i in (4,24,44,64,84)]
def validate():
    losses=[]
    with torch.no_grad():
        for i,b in enumerate(validation):
            torch.manual_seed(319+i);losses.append(m.compute_loss(b)[0].item())
    return float(np.mean(losses))
opt=torch.optim.AdamW(m.parameters(),lr=1e-4,betas=(.95,.999),eps=1e-8,weight_decay=1e-6,foreach=False)
r={'scope':'Seeded original FlowPolicy training of all 255757787 parameters. 9 demonstration episodes for training, one disjoint episode for validation; 128 minibatches of 4, matched noise and windows. Constant lr 1e-4 without EMA. Linear matmuls on TT for the TT arm; convolution, optimizer and remaining ops on CPU.','mode':mode,'updates':updates,'seed':11,'train_episodes':len(ends)-1,'heldout_episodes':1,'batch':4,'window_schedule_sha256':__import__('hashlib').sha256(indices.tobytes()).hexdigest(),'validation_l1_or_original_flow_loss':{'0':validate()}}
dst=output.parent/('flow_extended_'+mode+'.json')
def save():dst.write_text(json.dumps(r,indent=2))
save();start=time.monotonic()
for i,positions in enumerate(indices):
    torch.manual_seed(725+i);opt.zero_grad(set_to_none=True);l=m.compute_loss(batch(positions))[0];l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
    if (i+1) in [16,32,64,128]:
        r['validation_l1_or_original_flow_loss'][str(i+1)]=validate();r['completed_updates']=i+1;r['seconds']=time.monotonic()-start;save();print(i+1,r['validation_l1_or_original_flow_loss'],flush=True)
r['device_counts']=dict(be.counts);save()
torch.save(m.state_dict(),root/'generated'/('flow-extended-'+mode+'.pt'))
be.close()
