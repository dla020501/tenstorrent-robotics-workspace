"""Collect the measured three-way numerical and full-native cases and make the public replay ZIP."""
from pathlib import Path
import json, hashlib,zipfile
D=Path(__file__).resolve().parent
r=D/'results'
def load(n):return json.loads((r/(n+'.json')).read_text())
def source(repo,commit,path):return f'https://github.com/{repo}/blob/{commit}/{path}'
dex='fc21a822f4c774e242eb6f1ab4a235788de7aba9'
specs={
'humanvla':('HumanVLA','VLANetwork.actor_mlp[-1]','Frozen student checkpoint, real 32-frame OMOMO batch. RGB branch blank, text zero. The upstream get_action method is preserved for the original smoke check; the three-way layer uses its real hidden states and next-joint-MSE cotangent.',source('AllenXuuu/HumanVLA','b910bb1543a0ae18bd4167990b568dd389f05e52','models/dagger/vla_network.py')),
'divla':('Diffusion-VLA','ConditionalUnet1D.combine','The DiVLA author training script selects this exact U-Net in the shared DexVLA repository; no separate complete DiVLA checkpoint or full paper-model baseline. Real frozen Qwen2-VL features, state and actual noise-loss cotangent from episode 47.',source('juruobenruo/DexVLA',dex,'policy_heads/models/unet_diffusion/modeling_unet_diffusion.py')),
'dexvla':('DexVLA','ScaleDP.final_layer.linear','Released Stage 1 backbone and its actual diffusion-loss cotangent on episode 47. The absent final head was initialized identically. The capture harness uses FP32 timestep embedding instead of the source hardcoded BF16. No Stage 3 recovery or full real-robot training.',source('juruobenruo/DexVLA',dex,'policy_heads/models/transformer_diffusion/modeling_scaledp.py')),
'edgevla':('EdgeVLA','MLPProjector.projector[2]','Author projector, initialized due to missing checkpoint. Real frozen DINO+SigLIP tokens and selected Qwen2 decoder CE. Original full decoder and official checkpoints unavailable in the earlier run; no verified full source pipeline.',source('kscalelabs/evla','e814a13e76d2b5625c8809596478c40364382346','prismatic/util/nn_utils.py')),
'dreamvla':('DreamVLA','DiT.FinalLayer.linear','Released DreamVLA LIBERO Object checkpoint, real inputs and gradients through author action_model.loss at frame 24 demo 8. The vision conditions are captured on the host.',source('Zhangwenyao1/DreamVLA','2318020723b774f928bd328d807bae8f14b3b9f4','models/action_model/models.py')),
'smolvla':('SmolVLA','lm_expert.layers[0].mlp.gate_proj (nn.Linear)','Real installed LeRobot expert weights, gate input, and cotangent from actual policy flow loss on heldout demo 46 frame 32. The full policy default PyTorch test uses the same checkpoint at LIBERO training frame 24, reported separately.',source('huggingface/lerobot','b9cb121cb7d4e3e26ec5c906d08dda68d151ba52','src/lerobot/policies/smolvla/smolvlm_with_expert.py')),
'groot':('GR00T N1.5','CategorySpecificLinear.forward, action_decoder.layer2','Unchanged upstream class from release N1.5, 32 category weights and biases, actual hidden states and exact category-specific decoder weight from the GGUF model. Independent small next-action MSE checks backward; this head probe does not use the original end-to-end flow loss. The new FP32 port selects the same category upfront on CPU and executes its projection weight product and SGD on NPU.',source('NVIDIA/Isaac-GR00T','4af2b622892f7dcb5aae5a3fb70bcb02dc217b96','gr00t/model/action_head/flow_matching_action_head.py'))}
def full_training(prefix, arms):
    return {arm:load(prefix+'-full-'+arm) for arm in arms if (r/(prefix+'-full-'+arm+'.json')).is_file() and 'status' in load(prefix+'-full-'+arm)}
rows=[]
for id,(name,op,note,url) in specs.items():
    cpu,native,port=[load(id+'-'+t) for t in ['cpu','native','port']]
    assert len({x['input_sha256']+x['weight_sha256']+x['cotangent_sha256'] for x in [cpu,native,port]})==1
    assert all(x['pcie']['actual_node']=='/dev/tenstorrent/29' and x['pcie']['endpoint']['current_link_width']=='8' and x['pcie']['upstream_port']['current_link_width']=='8' for x in [native,port])
    decoders={arm:load(id+'-author-'+arm) for arm in ('cpu','native','cpu-portable','port') if (r/(id+'-author-'+arm+'.json')).is_file() and load(id+'-author-'+arm)['status']!='harness-error'}
    rows.append(dict(decoder_trials=decoders,id=id,name=name,original_framework='PyTorch',module=op,scope=note,source=url,shape=cpu['logical_shape'],cpu=cpu,native=native,port=port,
                     full=full_training({'smolvla':'smol','humanvla':'human','dreamvla':'dream'}.get(id,id), ['cpu','native','port','cpu-mask-fix','native-mask-fix','cpu-type-fix','native-type-fix','cpu-fp32','native-fp32','port-fp32','native-type-fix-fp32'])))
j=[load('octo-jax-cpu'),load('octo-jax-native'),load('octo-port')]
full={}
for arm in ['cpu','native','port','cpu-pixels-f32','native-pixels-f32']:
    if (r/('octo-full-'+arm+'.json')).is_file():
        rec=load('octo-full-'+arm)
        if 'failed to initialize FW' in rec.get('message',''):
            rec['outcome_kind']='board initialization failure, no model code reached'
        if 'same horizon' not in rec.get('message',''):full[arm]=rec
rollouts={arm:load('octo-rollout-'+arm) for arm in ('cpu','port') if (r/('octo-rollout-'+arm+'.json')).is_file() and load('octo-rollout-'+arm).get('status')=='completed'}
rollout_pair=load('octo-rollout-pair') if (r/'octo-rollout-pair.json').is_file() else {}
native_compile=load('octo-native-stochastic-compile') if (r/'octo-native-stochastic-compile.json').is_file() else {}
rows.append(dict(rollouts=rollouts,rollout_pair=rollout_pair,native_stochastic_sampler_compile=native_compile,id='octo',name='Octo-Small 1.5',original_framework='JAX / Flax',module='ScoreActor diffusion denoiser (all 3 residual blocks / all layer gradients for native JAX; port updates final linear)',source=source('octo-models/octo','241fb3514b7c40957a86d869fecb7c7fc353f540','octo/model/components/diffusion.py'),scope='Full original JAX diffusion score module at matched scalar supervised MSE on fixed LIBERO features/noise; no PyTorch proxy. Whole vision, T5 transformer and denoiser from raw inputs tested separately. Captured-embedding port is hybrid.',cpu=j[0],native=j[1],port=j[2],full=full))
summary=dict(protocol='Unmodified module CPU vs default native backend vs explicit FP32 port. PyTorch cases hold real incoming cotangent fixed to compare parameter gradients/SGD. Scope and exceptions listed per row. Numbers are not success rates. x8 device identified through process descriptor and upstream sysfs.',rows=rows)
(D/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
with zipfile.ZipFile(D/'replay.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for f in sorted([*D.glob('*.py'),*D.glob('*.sh'),*r.glob('*.json'),*r.glob('*.mlir'),*r.glob('*.log'),*r.glob('octo-rollout-*.mp4'),*r.glob('octo-rollout-*-actions.npz'),*(D/'rollsim').glob('*.py'),D/'summary.json',D/'README.md',D/'work/octo/config.json',D/'work/octo/example_batch.msgpack',D/'work/t5-base/config.json',D/'work/octo/dataset_statistics.json',D/'work/hf-files.json']):
        if f.is_file():z.write(f,f.relative_to(D))
    for fp in [D/'fixtures/octo-embedding.npz',D/'fixtures/octo-full-input.npz',D/'work/full-jax-live.json']:
        if fp.exists():z.write(fp,fp.relative_to(D))
with zipfile.ZipFile(D/'replay.zip') as z:assert z.testzip() is None
print(len(rows),[(row['id'],list(row['full'])) for row in rows],(D/'replay.zip').stat().st_size)
