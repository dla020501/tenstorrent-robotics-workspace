"""One real training-frame CPU/NPU forward, all-gradient and AdamW comparison.

Fixed identical Qwen cache isolates FM math. CPU FP32 is the numerical reference;
this is not the full CPU BF16 batch32 training reproduction or a rollout test.
"""
import hashlib
import json
from pathlib import Path


def cpu():
    from tenstorrent.offline_devices import deny_npu_access
    deny_npu_access()
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from models.rdt_runner import RDTRunner
    torch.set_num_threads(16)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/real_training_math_20261112')
    root.mkdir(exist_ok=True); assert not (root / 'cpu.pt').exists()
    prior = root.parent / 'cpu_reactive_teacher_20261108'
    rows = torch.load(prior / 'corrected_cpu_features.pt', weights_only=True, mmap=True)
    record = next(row for row in rows['train'] if row['key'] == '1002_0120')
    cfg = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    weights = prior / 'weights_step_000250.pt'
    model = RDTRunner(cfg['action_dim'], cfg['pred_horizon'],
        {key: cfg[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        cfg['act_pos_emb_config'], state_dim=cfg['state_dim'], dtype=torch.float32).eval()
    model.load_state_dict(torch.load(weights, weights_only=True, mmap=True), strict=True)
    cache = [tuple(value.float() for value in pair) for pair in record['cache']]
    noise = torch.randn((1, 24, 20), generator=torch.Generator().manual_seed(2026111201))
    timestep = torch.tensor([.5]); target = record['normalized'].float()
    mixed = target * .5 + noise * .5
    with sdpa_kernel(SDPBackend.MATH):
        pred = model.predict_velocity(None, cache, record['mask'], None, record['states'], mixed, timestep)
        loss = torch.nn.functional.mse_loss(pred, target - noise)
        loss.backward()
    gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    assert len(gradients) == 250
    torch.save(dict(config=cfg, weights=str(weights), cache=cache, mask=record['mask'],
        state=record['states'], actions=target, noise=noise, timestep=timestep,
        prediction=pred.detach(), loss=loss.detach(), gradients=gradients), root / 'cpu.pt')
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(.9,.999), eps=1e-8, weight_decay=.01, foreach=False)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step(); torch.save(model.state_dict(), root / 'cpu_after.pt')
    (root / 'registration.json').write_text(json.dumps({'scope': __doc__, 'sample': record['key'],
        'weight_sha256': hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest(),
        'same_fixed_cache_noise_timestep_targets': True, 'frozen_conditioner_not_tested': True,
        'forward_nrmse_gate': 1e-4, 'gradient_nrmse_gate': 1e-3,
        'cpu_gradient_norm_before_clip': float(norm), 'cpu_loss': float(loss.detach()),
        'source_sha256': hashlib.file_digest(Path(__file__).open('rb'), 'sha256').hexdigest()}, indent=2)+'\n')
    print('CPU forward/backward/AdamW reference complete', flush=True)


def native():
    import os
    os.environ['TT_VISIBLE_DEVICES'] = '5'
    os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
    os.environ.pop('TT_METAL_WATCHER', None)
    import torch
    import ttnn
    import ttml
    from tenstorrent.ttml_fm import TTMLFMExpert
    from tenstorrent.checkpoint_layout import from_ttml_layout
    from tenstorrent.clip_grad import Fp32ClipGradNorm
    from tenstorrent.verify_fusion_device import device_handles
    torch.set_num_threads(8)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/real_training_math_20261112')
    result = root / 'native.json'; assert not result.exists()
    data = torch.load(root / 'cpu.pt', weights_only=True, mmap=True)
    report = {'completed': False, 'stage': 'opening PCI5', 'scope': __doc__, 'gradient_errors': {}}
    result.write_text(json.dumps(report, indent=2)+'\n')
    assert not device_handles()
    context = ttml.autograd.AutoContext.get_instance(); context.open_device([1,1],[0])
    assert device_handles() == [5]; device = context.get_device()
    model = TTMLFMExpert(data['config'], torch.load(data['weights'], weights_only=True, mmap=True), dtype=ttnn.float32)
    leaves = [ttml.autograd.Tensor.from_numpy(data[name].float().reshape(shape).numpy(), ttnn.TILE_LAYOUT, ttnn.float32)
        for name, shape in [('state',(1,1,1,20)),('actions',(1,1,24,20)),('noise',(1,1,24,20))]]
    for value in leaves: value.set_requires_grad(False)
    length = data['mask'].shape[-1]; padded = (length + 31) // 32 * 32
    cache = [tuple(ttml.autograd.Tensor.from_numpy(torch.nn.functional.pad(value,(0,0,0,padded-length)).numpy(),
        ttnn.TILE_LAYOUT, ttnn.float32) for value in pair) for pair in data['cache']]
    for pair in cache:
        for value in pair: value.set_requires_grad(False)
    mask = torch.nn.functional.pad(data['mask'].float(), (0,padded-length)).reshape(1,1,1,padded).expand(1,1,32,padded).contiguous()
    mask = ttml.autograd.Tensor.from_numpy(mask.numpy(), ttnn.TILE_LAYOUT, ttnn.float32); mask.set_requires_grad(False)
    timestep = ttnn.from_torch(data['timestep'].reshape(1,1,1,1),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
    parameters = ttml.NamedParameters()
    for name in data['gradients']: parameters[name] = model.parameters[name]
    optimizer = ttml.optimizers.AdamWFullPrecision(parameters,
        ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-5,beta1=.9,beta2=.999,epsilon=1e-8,weight_decay=.01))
    loss = model.loss(*leaves, timestep, cache, mask)
    pred = torch.from_numpy(model.trace['prediction'].to_numpy(ttnn.float32, precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape(1,24,20)
    report.update(stage='backward', loss=float(loss.to_numpy(ttnn.float32).reshape(-1)[0]),
        forward_nrmse=float((pred-data['prediction']).double().norm()/data['prediction'].double().norm()))
    result.write_text(json.dumps(report,indent=2)+'\n'); loss.backward(False)
    for name, expected in data['gradients'].items():
        param = parameters[name]; assert param.is_grad_initialized()
        grad = from_ttml_layout(name, ttnn.to_torch(param.get_grad()), model.original_shapes[name], model.kv_heads, model.head_dim)
        assert torch.isfinite(grad).all()
        a,b = grad.double().flatten(), expected.double().flatten()
        report['gradient_errors'][name] = {'nrmse': float((a-b).norm()/b.norm().clamp_min(1e-30)),
            'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30)), 'max_abs':float((a-b).abs().max())}
    report['gradient_gate_failures'] = [name for name,row in report['gradient_errors'].items() if row['nrmse']>1e-3]
    report.update(stage='AdamW', gradient_tensors_compared=250)
    result.write_text(json.dumps(report,indent=2)+'\n')
    report['native_gradient_norm_before_clip'] = float(ttnn.to_torch(Fp32ClipGradNorm(parameters,1.)()).reshape(-1)[0])
    optimizer.step()
    actual = model.export_checkpoint(); torch.save(actual,root/'native_after.pt')
    expected = torch.load(root/'cpu_after.pt',weights_only=True,mmap=True)
    initial = torch.load(data['weights'],weights_only=True,mmap=True)
    report['update_errors'] = {}
    for name in data['gradients']:
        a = (actual[name]-initial[name]).double(); b = (expected[name]-initial[name]).double()
        report['update_errors'][name] = {'delta_nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
            'max_abs_parameter_difference':float((actual[name]-expected[name]).abs().max())}
    report.update(completed=True,stage='completed',
        forward_and_all_gradient_gates_passed=report['forward_nrmse']<=1e-4 and not report['gradient_gate_failures'])
    context.reset_graph();ttml.close_device_mesh()
    result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key not in ['gradient_errors','update_errors']},indent=2),flush=True)
