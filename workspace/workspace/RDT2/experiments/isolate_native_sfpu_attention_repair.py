"""Factor the known seed53/query6 failure into Qwen conditioning and FM sampling."""
import json
from pathlib import Path


def cpu(stage):
    from tenstorrent.offline_devices import deny_npu_access
    deny_npu_access()
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from models.rdt_runner import RDTRunner
    torch.set_num_threads(16)
    assets = Path('/data/s2/minseok/rdt2-assets'); root = assets / 'evidence/real_training_math_20261112'
    cfg = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    if stage == 'prepare':
        assert not (root/'failure_cpu.pt').exists()
        records = torch.load(assets/'evidence/native_cpu_initialized_20261108/cpu_numeric_on_native_trajectories.pt',weights_only=True)
        item = next(row for row in records if row['case']['phase']=='cpu250_development53' and row['case']['query']==6)
        qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
        qwen.model.layers=torch.nn.ModuleList(qwen.model.layers[:14]);qwen.lm_head=torch.nn.Identity()
        with torch.inference_mode(): features=qwen(**item['raw_inputs'],use_cache=True)
        cache=[tuple(v.float().clone() for v in features.past_key_values[i]) for i in range(14)]
        bank=torch.load(assets/'evidence/native_cpu_weights_20261108/cpu_noise_bank.pt',weights_only=True)
        torch.save(dict(item=item,cache=cache,noise=bank['53'][6]),root/'failure_cpu.pt')
        return
    data=torch.load(root/'failure_cpu.pt',weights_only=True)
    native=torch.load(root/'failure_native_sfpu_attention_repair.pt',weights_only=True)
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {k:cfg[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},cfg['act_pos_emb_config'],state_dim=20,dtype=torch.float32).eval()
    model.load_state_dict(torch.load(assets/'evidence/cpu_reactive_teacher_20261108/weights_step_000250.pt',weights_only=True,mmap=True))
    length=data['item']['raw_inputs']['attention_mask'].shape[-1]
    cache=[tuple(v[:,:,:length].clone() for v in pair) for pair in native['cache']]
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        pred=model.predict_action(lang_kv_cache=cache,lang_attn_mask=data['item']['raw_inputs']['attention_mask'].bool(),
            state_tokens=torch.zeros(1,1,20),noisy_action=data['noise'].clone())
    reference=data['item']['cpu_normalized']
    report={'completed':True,'scope':__doc__,'seed':53,'query':6,'relative_errors':{},'limits':'One failed observation; no matched full training/rollout yet; this does not identify a specific Qwen operator.'}
    pairs=[('native_FM_cpu_KV_vs_cpu_FM_cpu_KV',native['cpu_cache_action'],reference),
        ('cpu_FM_native_KV_vs_cpu_FM_cpu_KV',pred,reference),
        ('native_FM_native_KV_vs_cpu_FM_native_KV',native['native_cache_action'],pred),
        ('native_FM_native_KV_vs_cpu_FM_cpu_KV',native['native_cache_action'],reference)]
    for label,a,b in pairs:
        report['relative_errors'][label]=float((a.double()-b.double()).norm()/b.double().norm().clamp_min(1e-30))
    report['cache_layer_errors']=[{'layer':i,'key_or_value':j,'nrmse':float((a[:,:,:length].double()-b.double()).norm()/b.double().norm())}
        for i,(aa,bb) in enumerate(zip(native['cache'],data['cache'])) for j,(a,b) in enumerate(zip(aa,bb))]
    (root/'conditioning_isolation_sfpu_attention_repair.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cache_layer_errors'},indent=2),flush=True)


def native():
    import os
    os.environ['TT_VISIBLE_DEVICES']='5';os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal';os.environ.pop('TT_METAL_WATCHER',None)
    import torch,ttnn,ttml
    from ttml.common.utils import no_grad
    from tenstorrent.fm_policy import NativeFMPolicy
    from tenstorrent.verify_fusion_device import device_handles
    from experiments.rdt2_sim.sfpu_frozen_attention import SFPUAttentionVision as MatrixCoreAttentionVision,SFPUAttentionLanguage as MatrixCoreAttentionLanguage
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/real_training_math_20261112'
    assert not (root/'failure_native_sfpu_attention_repair.pt').exists();data=torch.load(root/'failure_cpu.pt',weights_only=True)
    assert not device_handles();context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0]);assert device_handles()==[5]
    device=context.get_device();policy=NativeFMPolicy(device,weights=torch.load(assets/'evidence/cpu_reactive_teacher_20261108/weights_step_000250.pt',weights_only=True,mmap=True))
    policy.conditioner.vision.__class__=MatrixCoreAttentionVision;policy.conditioner.language.__class__=MatrixCoreAttentionLanguage
    from PIL import Image
    raw=policy.prepare_inputs(Image.open(data['item']['case']['image']).convert('RGB'),data['item']['instruction'])
    assert all(torch.equal(raw[key],data['item']['raw_inputs'][key]) for key in ['input_ids','attention_mask','pixel_values','image_grid_thw'])
    with no_grad():
        _,kv,_,length=policy.conditioner.forward(raw,return_cache=True)
        host_cache=[tuple(ttnn.to_torch(v.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float() for v in kv[i]) for i in range(14)]
        policy.conditioner.vision.trace.clear();policy.conditioner.language.trace.clear()
    context.reset_graph();outputs={'cache':host_cache}
    for label,cache in [('native_cache_action',host_cache),('cpu_cache_action',data['cache'])]:
        padded=(length+31)//32*32
        pairs=[tuple(ttml.autograd.create_tensor(ttnn.from_torch(torch.nn.functional.pad(v,(0,0,0,padded-v.shape[-2])),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device),False) for v in pair) for pair in cache]
        state=ttml.autograd.Tensor.from_numpy(torch.zeros(1,1,1,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);state.set_requires_grad(False)
        noise=ttml.autograd.Tensor.from_numpy(data['noise'].reshape(1,1,24,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);noise.set_requires_grad(False)
        mask=torch.nn.functional.pad(raw['attention_mask'].float(),(0,padded-length)).reshape(1,1,1,padded).expand(1,1,32,padded).contiguous()
        mask=ttml.autograd.Tensor.from_numpy(mask.numpy(),ttnn.TILE_LAYOUT,ttnn.float32);mask.set_requires_grad(False)
        with no_grad():out=policy.expert.predict_action(state,noise,pairs,mask)
        outputs[label]=torch.from_numpy(out.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape(1,24,20)
        policy.expert.trace.clear();context.reset_graph()
    torch.save(outputs,root/'failure_native_sfpu_attention_repair.pt');context.reset_graph();ttml.close_device_mesh()
