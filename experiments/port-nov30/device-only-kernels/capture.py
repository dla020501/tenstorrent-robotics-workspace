"""Extract the first VAE norm input from the released ACT checkpoint and recorded ALOHA training batch."""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
from unittest.mock import patch
import argparse
import hashlib
import json

parser = argparse.ArgumentParser()
parser.add_argument('original_probe', type=Path)
parser.add_argument('conv_capture', type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parent
spec = spec_from_file_location('model_source', args.original_probe)
source = module_from_spec(spec)
spec.loader.exec_module(source)
torch = source.torch
torch.set_num_threads(4)

def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

checkpoint = source.root/'downloads/act_aloha_sim_transfer_cube_human'
batch_file = source.root/'generated/act_train_inputs.pt'
batch = torch.load(batch_file, weights_only=True)[0]
net = source.configured(checkpoint)
name = 'model.vae_encoder.layers.0.norm1'
class Captured(Exception):
    pass

def capture(layer, inputs):
    fixture = dict(x=inputs[0].detach().contiguous(), w=layer.weight.detach(), b=layer.bias.detach(), eps=layer.eps)
    torch.save(fixture, root/'inputs/layernorm.pt')
    raise Captured

net.get_submodule(name).register_forward_pre_hook(capture)
try:
    with torch.no_grad(), patch('torch.randn_like', side_effect=source.fixed_noise):
        net(batch)
except Captured:
    pass
assert (root/'inputs/layernorm.pt').exists()
import shutil
shutil.copyfile(args.conv_capture, root/'inputs/conv.pt')
record = {'checkpoint':'lerobot/act_aloha_sim_transfer_cube_human',
          'checkpoint_sha256':file_sha(checkpoint/'model.safetensors'),'training_batch_file_sha256':file_sha(batch_file),
          'batch_index':0,'posterior_noise_seed_if_reached':310,
          'layernorm':name,'captured_by':'Original CPU ACT forward, dropout disabled, eval batch norm, pre-hook on first VAE norm',
          'convolution':'model.encoder_img_feat_input_proj',
          'conv_capture':'Captured public ACT feature-map, weight, bias and upstream gradient from real first batch, using vector-equivalent LayerNorm CPU path for original capture'}
(root/'inputs/source.json').write_text(json.dumps(record,indent=2))
