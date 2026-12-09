import os,json,pathlib
import torch_xla
d=torch_xla.device()
from torch import ones
print((ones(1,device=d)+1).cpu())
print({str(x.resolve()) for x in pathlib.Path('/proc/self/fd').iterdir() if 'tenstorrent' in str(x.resolve())})
