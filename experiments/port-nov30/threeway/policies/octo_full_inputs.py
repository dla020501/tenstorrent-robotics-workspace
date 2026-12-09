from pathlib import Path
import h5py,numpy as np
from PIL import Image
from transformers import AutoTokenizer
D=Path(__file__).resolve().parent
tok=AutoTokenizer.from_pretrained('/data/s2/minseok/vla7/tokens/octo')
p=next(Path('/data/libero/libero_object').glob('*alphabet*'))
with h5py.File(p) as f:
    im=f['data/demo_8/obs/agentview_rgb'][23:25]
    actions=f['data/demo_8/actions'][25:29]
instruction=p.stem.removesuffix('_demo').replace('_',' ')
ids=tok(instruction,return_tensors='np',padding='max_length',max_length=16,truncation=True)
image=np.stack([np.asarray(Image.fromarray(row[::-1,::-1]).resize((256,256),Image.Resampling.BILINEAR)) for row in im])[None]
np.savez(D/'fixtures/octo-full-input.npz',images=image,ids=ids['input_ids'].astype(np.int32),mask=ids['attention_mask'].astype(np.int32),action=actions)
