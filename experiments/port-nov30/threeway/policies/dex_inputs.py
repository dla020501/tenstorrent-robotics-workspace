"""Extract the actual author decoder inputs from the three cameras of DexVLA demonstration 47."""
from pathlib import Path
import torch,sys
D=Path(__file__).resolve().parent;p=Path('/data/s2/minseok/port-nov30/regression/dex.py');s=p.read_text().split('be=TTBackend(device_ids=[0])')[0].replace('[(47,24),(47,68),(48,42)]+[(48,t) for t in (0,64,128,192,256,320)]','[(47,24)]');ctx={'__file__':str(p)};exec(compile(s,str(p),'exec'),ctx);a,state,hs=ctx['samples'][0];torch.save({'actions':a,'states':state,'hidden_states':hs},D/'fixtures/dex-original-input.pt')
