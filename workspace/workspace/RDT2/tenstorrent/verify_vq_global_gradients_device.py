"""Independent full VQ loss/all-729-VJP comparison on two real samples."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
import ttml
from tenstorrent.train_vq import NativeVQTrainer
from tenstorrent.qwen_metadata import prepare_metadata
from tenstorrent.verify_fusion_device import device_handles


def error(actual,expected):
    a,b=actual.double().flatten(),expected.double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    if not b.any():return {'nrmse':0.0 if not a.any() else float('inf'),'cosine':1.0 if not a.any() else 0.0}
    return {'nrmse':float((a-b).norm()/b.norm()),'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))}


def progress(stage,done,total):
    print(f'{stage}: {done}/{total}',flush=True)


def main(language_compute_dtype='bfloat16',matrix_weight_gradients=False,high_product=False,bilateral_product=False,production_bilateral=False,fused_product=False,staged_product=False,weight_gradient_only=False,production_mlp_weight_gradients=False):
    torch.set_num_threads(4)
    assert language_compute_dtype in ('bfloat16','float32')
    fp32=language_compute_dtype=='float32'
    assert not matrix_weight_gradients or fp32
    assert not high_product or (fp32 and not matrix_weight_gradients)
    assert not bilateral_product or (fp32 and not matrix_weight_gradients and not high_product)
    assert not production_bilateral or (fp32 and not matrix_weight_gradients and not high_product and not bilateral_product)
    assert not fused_product or (fp32 and not matrix_weight_gradients and not high_product and not bilateral_product and not production_bilateral)
    assert not staged_product or (fp32 and not any([matrix_weight_gradients,high_product,bilateral_product,production_bilateral,fused_product]))
    assert not weight_gradient_only or (fp32 and not any([matrix_weight_gradients,high_product,bilateral_product,production_bilateral,fused_product,staged_product]))
    assert not production_mlp_weight_gradients or (fp32 and not any([matrix_weight_gradients,high_product,bilateral_product,production_bilateral,fused_product,staged_product,weight_gradient_only]))
    use_high_product=high_product or bilateral_product
    assets=Path('/data/s2/minseok/rdt2-assets')
    reference=assets/('evidence/vq_global_fp32_reference' if fp32 else 'evidence/vq_global_mixed_reference')
    cpu_report=json.loads((reference/'result.json').read_text());assert cpu_report['passed']
    data=torch.load(reference/'evidence.pt',weights_only=True,mmap=True,map_location='cpu')
    root=assets/('evidence/vq_global_mlp_weight_gradient_production_device' if production_mlp_weight_gradients else 'evidence/vq_global_weight_gradient_bilateral_device' if weight_gradient_only else 'evidence/vq_global_staged_bilateral_device' if staged_product else 'evidence/vq_global_fused_bilateral_device' if fused_product else 'evidence/vq_global_bilateral_production_device' if production_bilateral else 'evidence/vq_global_bilateral_product_device' if bilateral_product else 'evidence/vq_global_high_product_device' if high_product else 'evidence/vq_global_fused_weight_gradient_production_device' if matrix_weight_gradients else
        'evidence/vq_global_fp32_compute_device' if fp32 else 'evidence/vq_global_mixed_device');root.mkdir(exist_ok=True)
    thresholds=({'gradient_nrmse':0.001,'gradient_cosine':0.999999,'pixel_gradient_nrmse':0.001,
        'hidden_nrmse':0.0001,'logit_nrmse':0.0001,'loss_atol':0.0001,'loss_rtol':0.00001} if fp32 else
        {'gradient_nrmse':0.08,'gradient_cosine':0.995,'pixel_gradient_nrmse':0.08,
        'hidden_nrmse':0.03,'logit_nrmse':0.03,'loss_atol':0.03,'loss_rtol':0.02})
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'optimizer_updates':0,
        'language_parameter_dtype':'bfloat16','language_compute_dtype':language_compute_dtype,
        'vision_dtype':'float32','thresholds':thresholds,
        'language_projection_backend':'staged large MLP weight-VJPs; production bilateral forward/dx/other-dw; resident LM-head' if weight_gradient_only or production_mlp_weight_gradients else 'two-phase prepared-operand bilateral products; resident LM-head' if staged_product else 'single-program bilateral decoder products; resident LM-head' if fused_product else 'bilateral BFP4 high-product decoder forward/dx/dw; resident LM-head' if bilateral_product or production_bilateral else 'low-bit high-product decoder forward/dx/dw; resident LM-head' if high_product else 'fused nonsquare decoder weight VJPs; six-matmul squares; resident SFPU forward/dx/LM-head' if matrix_weight_gradients else 'resident SFPU',
        'original_cpu_gradient_gates_waived':False,'microbatches':[],'gradient_errors':{},
        'verifier_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cpu_source_sha256':cpu_report['source_sha256']}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        trainer=NativeVQTrainer(batch_size=2,vision_dtype='float32',progress=progress,
            language_compute_dtype=language_compute_dtype)
        report['source_sha256']=dict(trainer.source_sha256)
        if fp32 and not matrix_weight_gradients and not use_high_product and not production_bilateral and not fused_product and not staged_product and not weight_gradient_only and not production_mlp_weight_gradients:
            from tenstorrent.split_qwen_language import ResidentQwenLanguage
            from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
            language=trainer.model.language
            assert type(language) is TTMLQwenLanguage
            language.__class__=ResidentQwenLanguage
            path=Path('tenstorrent/split_qwen_language.py')
            report['source_sha256'][str(path)]=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
        if matrix_weight_gradients:
            from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
            assert type(trainer.model.language) is TTMLQwenLanguage
            report['production_backend_substitution']=False
        if production_bilateral or production_mlp_weight_gradients:
            from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
            assert type(trainer.model.language) is TTMLQwenLanguage
            report['production_backend_substitution']=False
        if use_high_product:
            from tenstorrent.split_qwen_language import HighProductQwenLanguage
            from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
            assert type(trainer.model.language) is TTMLQwenLanguage
            trainer.model.language.__class__=HighProductQwenLanguage
            report['production_backend_substitution']=True
            for name in ['split_qwen_language.py','split_high_product.py']:
                path=Path('tenstorrent')/name
                report['source_sha256'][str(path)]=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
        if fused_product:
            from tenstorrent.bilateral_qwen_language import FusedBilateralQwenLanguage
            from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
            assert type(trainer.model.language) is TTMLQwenLanguage
            trainer.model.language.__class__=FusedBilateralQwenLanguage
            report['production_backend_substitution']=True
            paths=[Path('tenstorrent/bilateral_qwen_language.py'),Path('tenstorrent/bilateral_matmul.py'),
                *sorted(Path('tenstorrent/kernels/bilateral_matmul').glob('*.cpp'))]
            for path in paths:report['source_sha256'][str(path)]=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
        if staged_product or weight_gradient_only:
            from tenstorrent.staged_bilateral_qwen_language import StagedBilateralQwenLanguage
            from tenstorrent.weight_gradient_bilateral_qwen_language import WeightGradientBilateralQwenLanguage
            from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
            assert type(trainer.model.language) is TTMLQwenLanguage
            trainer.model.language.__class__=WeightGradientBilateralQwenLanguage if weight_gradient_only else StagedBilateralQwenLanguage
            report['production_backend_substitution']=True
            paths=[Path('tenstorrent/staged_bilateral_matmul.py'),
                *sorted(Path('tenstorrent/kernels/staged_bilateral_matmul').glob('*.cpp'))]
            if weight_gradient_only:paths.append(Path('tenstorrent/weight_gradient_bilateral_qwen_language.py'))
            else:paths.extend([Path('tenstorrent/bilateral_qwen_language.py'),Path('tenstorrent/staged_bilateral_qwen_language.py')])
            for path in paths:report['source_sha256'][str(path)]=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
        assert trainer.data.fingerprint==cpu_report['dataset_fingerprint']
        assert all(trainer.versions['asset_sha256'][n]==h for n,h in cpu_report['checkpoint_hashes'].items())
        trainer.optimizer.begin(data['supervised_token_counts'])
        for micro,raw in enumerate(data['raw_inputs']):
            context.reset_graph()
            text_meta,vision_meta=prepare_metadata(trainer.model.config,raw,
                language_dtype=torch.float32 if fp32 else torch.bfloat16)
            inputs=trainer.model.vision.prepare_inputs(raw['pixel_values'].bfloat16(),vision_meta)
            report['stage']=f'complete native VQ microbatch {micro+1}';result.write_text(json.dumps(report,indent=2))
            features=trainer.model.vision.forward(*inputs)
            tokens,rotations,mask,image_metadata,length=trainer.model.language.prepare_inputs(text_meta)
            embedded=trainer.model.language.embed(tokens,features,image_metadata)
            hidden,_=trainer.model.language.forward(embedded,rotations,mask,False)
            loss,logits=trainer.model.language.causal_loss(hidden,raw['labels'])
            native_hidden=ttnn.to_torch(hidden.get_value(ttml.autograd.PreferredPrecision.NATIVE)).reshape(-1,3584)[:length]
            native_logits=ttnn.to_torch(logits.get_value(ttml.autograd.PreferredPrecision.NATIVE)).reshape(-1,trainer.model.config.text_config.vocab_size)
            count=data['supervised_token_counts'][micro]
            record={'key':data['keys'][micro],'hidden':error(native_hidden,data['final_hidden'][micro].reshape(-1,3584)),
                'logits':error(native_logits[:count],data['selected_logits'][micro].reshape(count,-1)),
                'loss':float(loss.to_numpy(ttnn.float32).reshape(-1)[0]),'cpu_loss':data['losses'][micro]}
            report['active_microbatch_forward']=record
            result.write_text(json.dumps(report,indent=2))
            loss.backward(False);trainer.optimizer.finish_backward()
            feature_value=ttnn.to_torch(features.get_value(ttml.autograd.PreferredPrecision.NATIVE)).reshape_as(data['features'][micro])
            feature_gradient=ttnn.to_torch(features.get_grad()).reshape_as(data['feature_gradients'][micro])
            record['features']=error(feature_value,data['features'][micro])
            record['feature_gradient']=error(feature_gradient,data['feature_gradients'][micro])
            torch.save({'hidden':native_hidden,'logits':native_logits[:count],'features':feature_value,
                'feature_gradient':feature_gradient,
                'final_norm_input':ttnn.to_torch(trainer.model.language.trace['layer_27'].get_value(ttml.autograd.PreferredPrecision.NATIVE)),
                'final_norm_input_gradient':ttnn.to_torch(trainer.model.language.trace['layer_27'].get_grad()),
                'hidden_gradient':ttnn.to_torch(hidden.get_grad()),'logit_gradient':ttnn.to_torch(logits.get_grad())},root/f'boundaries_{micro}.pt')
            pixels=ttnn.to_torch(inputs[0].get_grad()).reshape(-1,raw['pixel_values'].shape[-1])[:raw['pixel_values'].shape[0]]
            pixels=pixels.reshape(-1,4,pixels.shape[-1])[torch.argsort(vision_meta['window_index'])].reshape_as(raw['pixel_values'])
            record['pixel_gradient']=error(pixels,data['pixel_gradients'][micro])
            report['microbatches'].append(record);result.write_text(json.dumps(report,indent=2))
            del report['active_microbatch_forward']
            context.reset_graph();trainer.model.vision.trace.clear();trainer.model.language.trace.clear()
            del features,embedded,hidden,loss,logits,inputs
        assert set(trainer.optimizer.gradients)==set(data['gradients']) and len(data['gradients'])==729
        report['stage']='comparing all 729 weighted gradients';result.write_text(json.dumps(report,indent=2))
        for index,(name,gradient) in enumerate(trainer.optimizer.gradients.items()):
            actual=ttnn.to_torch(gradient).reshape_as(data['gradients'][name])
            report['gradient_errors'][name]=error(actual,data['gradients'][name])
            if index%32==0:
                result.write_text(json.dumps(report,indent=2));progress('CPU gradient comparison',index+1,729)
        report['gradient_failures']=[n for n,e in report['gradient_errors'].items()
            if e['nrmse']>thresholds['gradient_nrmse'] or e['cosine']<thresholds['gradient_cosine']]
        report['forward_passed']=all(e['hidden']['nrmse']<=thresholds['hidden_nrmse'] and
            e['logits']['nrmse']<=thresholds['logit_nrmse'] and
            abs(e['loss']-e['cpu_loss'])<=thresholds['loss_atol']+thresholds['loss_rtol']*abs(e['cpu_loss'])
            for e in report['microbatches'])
        report['input_gradient_passed']=all(e['pixel_gradient']['nrmse']<=thresholds['pixel_gradient_nrmse'] for e in report['microbatches'])
        report['passed']=not report['gradient_failures'] and report['forward_passed'] and report['input_gradient_passed']
        report['stage']='complete' if report['passed'] else 'full-model numerical gates remain open'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['gradient_errors','source_sha256']},indent=2),flush=True)
    assert report['passed']


if __name__=='__main__':main()
