"""CPU reference gradients after zero output and AdaLN gates have opened.

Replay the actual third batch from CPU2 weights, then compute a second
reference from the exact NPU2 weights. This is a diagnostic, not extra
optimizer updates in either registered training run.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import sys
import time
from pathlib import Path
import torch
from transformers import Qwen2_5_VLForConditionalGeneration


def main():
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    while not (root/'first_two_update_audit_complete.json').exists():
        assert not (root/'native_failure.json').exists()
        time.sleep(5)
    assert json.loads((root/'native_progress.json').read_text())['controlled_run']=='BF16_rotary_matched_fresh_initialization'
    out=root/'activated_corrected_gradient_audit';out.mkdir(exist_ok=False)
    sys.path.insert(0,str(root/'upstream_cpu'))
    from models.rdt_runner import RDTRunner
    batch=torch.load(root/'inputs/batch_000000003.pt',weights_only=True,mmap=True)
    config=json.loads((root/'expert_config.json').read_text())
    raw=batch['raw'];parts=[[[],[]] for _ in config['selected_layers']];offset=0;begin=time.monotonic()
    vlm=Qwen2_5_VLForConditionalGeneration.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cpu',local_files_only=True).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for sample in range(64):
            grid=raw['image_grid_thw'][sample:sample+1];count=int(grid.prod())
            single={'input_ids':raw['input_ids'][sample:sample+1],
                'attention_mask':raw['attention_mask'][sample:sample+1],
                'image_grid_thw':grid,'pixel_values':raw['pixel_values'][offset:offset+count]}
            result=vlm(**single,use_cache=True);offset+=count
            for destination,layer in zip(parts,config['selected_layers']):
                for values,value in zip(destination,result.past_key_values[layer]):values.append(value)
            del result
            (out/'progress.json').write_text(json.dumps({'stage':'CPU Qwen replay','images':sample+1,'seconds':time.monotonic()-begin})+'\n')
    assert offset==raw['pixel_values'].shape[0]
    cache=[tuple(torch.cat(values,dim=0) for values in pair) for pair in parts]
    torch.save(cache,out/'CPU_features_batch3.pt')
    del parts,vlm
    model=RDTRunner(state_dim=20,action_dim=20,pred_horizon=24,config=config,
        act_pos_emb_config=[('action',24),('register',4)],dtype=torch.bfloat16).to(dtype=torch.bfloat16).train()
    target=batch['target'].detach();states=batch['states'].detach()
    rows=[]
    for label,path in [('CPU2',root/'cpu_weights_step000000002.pt'),('NPU2',root/'native_weights_step000000002.pt')]:
        model.load_state_dict(torch.load(path,weights_only=True,mmap=True),strict=True);model.zero_grad(set_to_none=True)
        torch.set_rng_state(batch['CPU_rng_before_flow'])
        assert torch.equal(torch.randn(target.shape,dtype=target.dtype),batch['noise'])
        assert torch.equal(model.sample_timesteps(64,torch.device('cpu')),batch['times'])
        torch.set_rng_state(batch['CPU_rng_before_flow'])
        loss=model.compute_loss(state_tokens=states,action_gt=target,lang_kv_cache=cache,
            lang_attn_mask=raw['attention_mask'].bool())
        loss.backward()
        gradients={name:p.grad.detach().clone() for name,p in model.named_parameters() if p.grad is not None}
        assert len(gradients)==250 and all(torch.isfinite(g).all() for g in gradients.values())
        torch.save(gradients,out/f'{label}_third_batch_gradients.pt')
        norm=float(torch.stack([g.float().square().sum() for g in gradients.values()]).sum().sqrt())
        row={'initial_weights':label,'CPU_loss_BF16':float(loss.detach()),'gradient_norm_FP32':norm,
             'active_gradient_tensors':len(gradients),'nonzero_gradient_tensors':sum(bool(g.count_nonzero()) for g in gradients.values()),
             'weights_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()}
        if label=='CPU2':
            actual=json.loads((root/'cpu_updates.jsonl').read_text().splitlines()[2])
            row['actual_CPU3_loss_reproduced']=float(loss.detach())==actual['flow_loss']
            row['actual_CPU3_gradient_norm']=actual['gradient_norm']
        rows.append(row);print(json.dumps(row),flush=True)
        del gradients
    report={'completed':True,'CPU_process_NPU_access_denied':True,'optimizer_updates':0,
        'batch':3,'global_batch':64,'CPU_Qwen_partition':'same per-image backend as registered CPU trainer',
        'rows':rows,'scope':'corrected controlled run; CPU3 replay plus same corrected NPU2 weights CPU gradient reference; no robot success test'}
    (out/'CPU_reference.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'progress.json').write_text(json.dumps({'completed':True,'stage':'CPU gradients saved'})+'\n')


if __name__=='__main__':main()
