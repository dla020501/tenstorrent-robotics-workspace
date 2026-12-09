"""Bundle runnable experiment sources, recorded tensors and compiler diagnostics for publication."""
from pathlib import Path
import io,json,shutil,hashlib,zipfile
import torch
base=Path(__file__).resolve().parent
dist=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist')
code=dist/'code/native';data=dist/'data/native';code.mkdir(exist_ok=True)
def arc(path,items,extra):
 with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for target,src in items:z.write(src,target)
  for name,content in extra.items():z.writestr(name,content)
def files(root,patterns,sub=''):
 return [(sub+f.relative_to(root).as_posix(),f) for pat in patterns for f in sorted(root.glob(pat)) if f.is_file()]
heads=base/'heads';demo=base.parent/'demo';o=base/'openpi'
items=files(heads,['*.py','*.sh','*.json','logs/*.log','clips/*.npy','clips/*.json','fixed-hw/hardware.json'],'threeway/heads/')
items+=files(demo,['*.py','README.md','results/adapter-extended-weights.pt'],'demo/')
items+=files(Path('/workspace/workspace/tt_smolvla'),['__init__.py','tt_backend.py'],'tt_smolvla/')
extra={}
for f in heads.glob('*-features.pt'):
 raw=torch.load(f,weights_only=True);bf=io.BytesIO()
 torch.save({k:raw[k] for k in ['x','weight','bias','y','pred']},bf)
 extra['threeway/heads/'+f.name]=bf.getvalue()
extra['README.md']='''Run python verify_cpu.py from this directory with PyTorch on CPU to replay the three untouched output projections. For the NPU run threeway/heads/fixed.py in the Torch-XLA/Tenstorrent plugin environment, select a locally attested Gen5 x8 device, and adjust hardware.py device indices to your host. Source scripts, complete logs, paired rollout actions and their post-training head weights are included. To regenerate full policy tests or rollouts, provision the original checkpoints, LIBERO benchmark and dataset paths in demo scripts, including the original Prismatic repositories. threeway/heads/capture.py recreates the full hidden states used by fullhead.py. The small frozen fixtures here deliberately contain the final-layer features only. Other modules and large pretrained weights are specified by the scripts.'''
extra['verify_cpu.py']='''from pathlib import Path
import json,torch
root=Path(__file__).parent/'threeway/heads'
ref=json.loads((root/'fixed.json').read_text())
for f in sorted(root.glob('*-features.pt')):
 r=torch.load(f,map_location='cpu',weights_only=True)
 name=f.name.split('-features')[0]
 y=torch.nn.functional.linear(r['x'].reshape(-1,r['weight'].shape[1]),r['weight'],r['bias'])
 loss=(y-r['y'].reshape(-1,7)).abs().mean().item()
 assert abs(loss-ref[name]['native-cpu']['loss'])<2e-5
 print(name,loss)
'''
arc(code/'three-heads.zip',items,extra)
items=files(o,['*.py','*.sh','*.log','*.json','*.mlirbc','host-rng-input-*.npy','rollout-first-observation.npz','sample-input-*.npy','graph-sampler-cpu-output.npy','fp32-input-*.npy','graph-input-*.npy','jax-feature.npz','proj-*.npz'],'threeway/openpi/')
items+=files(heads,['worker.py','hardware.py','sim.py','sim_eval.py','record.py','libero_client.py','clips/pi0-jax-*.npy'],'threeway/heads/')
items+=[('threeway/jax_films.py',base/'jax_films.py')]
items+=files(o,['episode-*/device.json','episode-*/hardware.json'],'threeway/openpi/')
extra={'README.md':'''Full original source: https://github.com/Physical-Intelligence/openpi at 215abfb217dbac7d5f1273282331b9b1866c0479. For the original full model, download assets with threeway/openpi/fetch.py. This downloads ~12 GB from the authors. Provide the public PaliGemma tokenizer and original LIBERO dataset at paths in jax_model.py. Run jax_model.py and export_graph.py with the pinned openpi environment (JAX 0.5.3), restore_arrays.py and execute_graph.py as in source. The StableHLO, input manifest, non-weight inputs, hashes and full TT compiler log are supplied. To replay the final readout independently, the actual frozen weights, inputs and target are packed in jax-feature.npz. projection.py uses the original Flax NNX layer and an explicit pairwise port. Each arm writes its device provenance and numeric output. padded_readout.py and strict_readout.py are optional separate Torch/XLA controls. For five closed-loop trials, create threeway/heads/{logs,clips}, prepare their pinned Python and simulator environments, then use closed_loop.sh with arm cpu, native, port, cpu-after-native or cpu-after-port and a local CPU affinity list. The first three hold the trained weight fixed, the last two evaluate NPU-trained weights on original JAX CPU. The openpi source checkout, tokenizer and simulator paths are recorded in the scripts. fp32_full.sh tests original source with an FP32 backbone. sampler.sh exports the actual first real observation and the full ten-step action-generation graph. Scripts retain the tested host paths and CPU/PCIe selectors; change to your installation.'''}
arc(code/'openpi.zip',items,extra)
for f in [heads/'whole_policy.py',heads/'fixed.py',heads/'adapter_roll.py',o/'jax_model.py',o/'run_sampler.py',o/'closed_loop.py',o/'rollout_device.py',o/'projection.py',o/'execute_graph.py',base/'policies/compare.py',base/'policies/octo_full.py',base/'policies/smol_full.py']:
 shutil.copyfile(f,code/f.name)
with zipfile.ZipFile(base/'policies/fixtures.zip') as source:
 # Split by logical files so each volume is independently extractable.
 groups=[[],[],[]];sizes=[0,0,0]
 for entry in sorted(source.infolist(),key=lambda e:-e.compress_size):
  i=sizes.index(min(sizes));groups[i].append(entry);sizes[i]+=entry.compress_size
 for i,g in enumerate(groups,1):
  with zipfile.ZipFile(code/f'eight-inputs-{i}.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as dest:
   for e in g:dest.writestr(e.filename,source.read(e))
for name,m in [('adapter_torch','vla-adapter'),('oft_torch','openvla-oft'),('merge_tall','mergevla')]:
 path=heads/f'logs/policy-{name}-native-tt.log';src=path.read_text().splitlines()
 diags=[s.strip() for s in src if 'static assertion failed: Unsupported data format' in s]
 assert diags
 (data/(m+'-compiler.json')).write_text(json.dumps(dict(original_log=path.name,lines=list(dict.fromkeys(diags))[:4],file_in_zip='threeway/heads/logs/'+path.name),indent=2))
src=(o/'graph-native-tt.log').read_text().splitlines()
(data/'pi0-compiler.json').write_text(json.dumps(dict(file_in_zip='threeway/openpi/graph-native-tt.log',compiler=[s for s in src if 'failed to legalize' in s or 'Failed to convert from SHLO' in s]),indent=2))
