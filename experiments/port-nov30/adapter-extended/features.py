from policy import *
import hashlib
# Capture the feature actually consumed by the released output projection in
# inference mode. Training the final linear map needs no other activation.
dataset={'train': list(range(24)), 'holdout': list(range(36,48))}
fc=head.model.fc2
def get_features(_,x,y):
    X.append(x[0].detach().float().clone().reshape(-1,896))
    actual.append(y.detach().float().clone().reshape(-1,7))
hook=fc.register_forward_hook(get_features)
data={}
with h5py.File(p) as f, torch.no_grad():
    for split,episodes in dataset.items():
        X=[];actual=[];Y=[];ids=[]
        for ep in episodes:
            demo=f[f'data/demo_{ep}'];obs=demo['obs'];N=len(demo['actions'])
            # Three positions from different phases of the same demonstration.
            for t in [round((N-10)*v) for v in (.15,.5,.85)]:
                cmd=demo['actions'][t+1:t+9].astype(np.float32)
                cmd[:,6]=(1-cmd[:,6])/2
                Y.append(torch.from_numpy(norm(cmd,stats[key]['action'])))
                ids.append((ep,t))
                action(task,obs['agentview_rgb'][t][::-1,::-1],obs['eye_in_hand_rgb'][t][::-1,::-1],np.r_[obs['ee_states'][t],obs['gripper_states'][t]])
            print(split,ep,flush=True)
        assert len(X)==len(ids) and all(x.shape==(8,896) for x in X)
        X=torch.stack(X);Y=torch.stack(Y);raw=torch.stack(actual)
        assert torch.allclose(torch.nn.functional.linear(X,fc.weight,fc.bias),raw,atol=1e-5,rtol=1e-5)
        data[split]=dict(features=X,targets=Y,ids=ids)
hook.remove()
data['weight']=fc.weight.detach().contiguous();data['bias']=fc.bias.detach().contiguous()
data['task']=task;data['source']=str(p)
torch.save(data,root/'features.pt')
