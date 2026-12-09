from pathlib import Path
d=Path(__file__).parent
old=Path('/data/s2/minseok/fp32-nov29/policies-c')
a=(old/'dex_transfer.py').read_text().replace("for train,ev in [('cpu','cpu'),('cpu','tt'),('tt','cpu'),('tt','tt')]:","for train,ev in [('initial','cpu'),('tt','cpu')]:")
a=a.replace("be.enabled=ev=='tt';head.load_state_dict(torch.load(ROOT/'weights'/(n+'-'+train+'.pt'),weights_only=True))", """be.enabled=False
                    prior=Path('/data/s2/minseok/fp32-nov29/policies-c')
                    assert digest(init)==json.loads((prior/'records'/(n+'.json')).read_text())['initial_sha256']
                    state=init if train=='initial' else torch.load(prior/'weights'/(n+'-tt.pt'),weights_only=True)
                    head.load_state_dict(state)""")
a=a.replace("success=row[1],steps=row[2]","checkpoint_sha256=digest(state),success=row[1],steps=row[2]")
(d/'dex_transfer.py').write_text(a)
a=(old/'edge_roll.py').read_text().replace("head.load_state_dict(torch.load(ROOT/'weights'/('edge-'+tr+'.pt'),weights_only=True))","""prior=Path('/data/s2/minseok/fp32-nov29/policies-c')
assert digest(snap(head))==json.loads((prior/'records/edge.json').read_text())['initial_sha256']
if tr!='initial':
    head.load_state_dict(torch.load(prior/'weights'/('edge-'+tr+'.pt'),weights_only=True))
checkpoint_sha=digest(snap(head))""").replace("res.update(train=tr,eval=ev,scope=","res.update(train=tr,eval=ev,checkpoint_sha256=checkpoint_sha,scope=")
(d/'edge_roll.py').write_text(a)
