"""Restore the projection fixture by joining measured activations and the public checkpoint weight."""
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
import json
import torch

root = Path(__file__).resolve().parent
name = 'model.encoder_img_feat_input_proj'
entry = next(layer for layer in json.loads((root/'layers.json').read_text())['order'] if layer['name']==name)
checkpoint = root/'model.safetensors'
start = 135884664
size = 1048576
if checkpoint.exists():
    with checkpoint.open('rb') as stream:
        stream.seek(start)
        weight = stream.read(size)
else:
    url = ('https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/resolve/'
           'ba73b2766f1371cdc133ca4efb97eb090d744625/model.safetensors')
    request = Request(url,headers={'Range':f'bytes={start}-{start+size-1}'})
    with urlopen(request,timeout=90) as response:
        if response.status != 206:
            raise RuntimeError('Place the pinned model.safetensors beside this script, then rerun.')
        weight = response.read(size)
assert sha256(weight).hexdigest() == entry['w_sha']
fixture = torch.load(root/'inputs/projection-observations.pt',weights_only=True)
fixture['w'] = torch.frombuffer(bytearray(weight),dtype=torch.float32).reshape(entry['w']).clone()
for key in ('x','w','dy'):
    assert sha256(fixture[key].contiguous().numpy().tobytes()).hexdigest() == entry[key+'_sha']
torch.save(fixture,root/'inputs'/(name+'.pt'))
