"""Record the official checkpoint converter's variable-length input to the denoiser on real LIBERO observations."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent;E=Path('/data/s2/minseok/port-nov30/expert')
sys.path.insert(0,str(E));sys.argv[:]=[str(E/'residual_policy.py'),'octo']
template=(E/'residual_policy.py').read_text().split('frozen_action=action')[0]
text=template.replace('self.last_features=x.clone()', 'self.last_features=x.clone(); self.inputs.append(x.clone())').replace("p=Projection()","p=Projection();p.inputs=[]").replace("octo.head.diffusion.reverse.out.weight","octo.head.diffusion.reverse.in.weight")
g={'__file__':str(E/'residual_policy.py')};exec(compile(text,str(E/'residual_policy.py'),'exec'),g)
try:
    for i in range(1):
        g['client']._episode=1;g['client']._step=i
        g['action'](*g['samples'][i][:4])
    import numpy as np,h5py
    vals=g['p'].inputs
    with h5py.File(g['fpath']) as file: action=file['data/demo_8/actions'][25:29]
    np.savez(D/'fixtures/octo-embedding.npz',reverse_input=vals[0].numpy(),actions=action)
finally:
    g['srv'].terminate();g['srv'].wait()
