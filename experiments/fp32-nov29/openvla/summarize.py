"""Aggregate fresh Nov 29 FP32 numerical evidence for the site."""
import json
from pathlib import Path
import torch
r=Path(__file__).parent
def get(n):return json.loads((r/(n+'.json')).read_text())
c,b,v,h,n,e=(get(k) for k in ('cpu_fp32','cpu_bf16','vocab_device','head_device','native_attempt','embedding_fallback'))
assert h['vector_tree']['low_bit_probe_first']==2**-20 and h['matrix']['low_bit_probe_first']==0
assert h['vector_tree']['vs_same_cpu_binary_tree']['exact_elements']==1792
assert v['matrix']['full_logits']['elements']==v['vector_tree']['full_logits']['elements']==7*32064
metric=(torch.tensor(c['action_fp32'],dtype=torch.float32)[:6]-torch.tensor(b['action_fp32'],dtype=torch.float32)[:6]).abs().mean(dtype=torch.float32).item()
result=dict(model='OpenVLA 7B, released LIBERO Spatial',date='2026-11-29',device='Blackhole /dev/tenstorrent/9',
    skill='https://github.com/tenstorrent/tt-forge/blob/ea02477d91070c1a07cd4a75cee705fed384dbbe/skills/ttnn/SKILL.md',
    checkpoint='https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial/tree/962318cec55ac10993ff0f5f43eda9a270b4c873',
    samples='One fixed held-out LIBERO Spatial image, demo_11 t32. Seven greedy autoregressive prefixes. No FP32 rollout or SGD in this test.',
    source_dtype_counts=c['source_checkpoint_tensor_dtypes'],cpu_parameters=c['parameter_elements_by_loaded_dtype'],
    cpu_floating_buffers=c['floating_buffer_count_by_dtype'],fp32_parameter_bytes=c['parameter_bytes'],
    input_images_identical=c['image_sha256']==b['image_sha256'],token_inputs_identical=c['ids_sha256']==b['ids_sha256'],
    fp32_rounded_to_bf16_matches_input_hash=c['bf16_rounded_pixels_sha256']==b['pixels_sha256'],
    cpu_fp32_tokens=c['tokens'],cpu_bf16_tokens=b['tokens'],cpu_fp32_vs_cpu_bf16_mae_six_actions_fp32=metric,
    arithmetic='Unnormalized actions and all error differences, absolute values and MAE reductions in FP32. Token IDs and counts integral.',
    native_full_forward_completed=False,native_first_precision_boundary=n['first_narrowing']['traceback'][-2].strip(),
    native_first_required_cast=n['first_narrowing']['requested_tt_dtype'],native_embedding_reason=h['native_embedding']['error'].strip(),
    native_embedding_table=h['native_embedding']['table_shape'],stock_native_fp32_cache=n['stock_config_float32_cache_error'],
    embedding_workaround=e,tensor_low_bit_expected=2**-20,matrix_low_bit_probe=h['matrix']['low_bit_probe_first'],
    vector_low_bit_probe=h['vector_tree']['low_bit_probe_first'],action_row_elements=1792,matrix_action_row_mae_fp32=h['matrix']['vs_actual_cpu_logits']['mae'],
    vector_action_row_mae_fp32=h['vector_tree']['vs_actual_cpu_logits']['mae'],vector_action_rows_exact_vs_cpu_same_tree=h['vector_tree']['vs_same_cpu_binary_tree']['exact_elements'],
    vocabulary_elements=224448,vocabulary={k:dict(**v[k]['full_logits'],argmax_matches=v[k]['full_argmax_matches'],seconds_wall=v[k]['seconds_full_vocab']) for k in ('matrix','vector_tree')},
    vector_over_matrix_time_full_vocab=v['vector_tree']['seconds_full_vocab']/v['matrix']['seconds_full_vocab'],
    vector_over_matrix_time_warm_256row_median=v['vector_tree']['subset_time_median_s']/v['matrix']['subset_time_median_s'],
    timing_scope=v['timing_scope'],interpretation='Teacher-forced policy head on fixed full CPU FP32 hidden states, not full accelerator policy execution. Speed ratios apply to this implementation and transfer boundary.',
    code=['cpu_reference.py','strict_native.py','head_device.py','fp32_head_ops.py','vocab_device.py','embedding_fallback.py','summarize.py','run.sh'],
    raw=['cpu_fp32.json','cpu_bf16.json','native_attempt.json','head_device.json','vocab_device.json','embedding_fallback.json'])
(r/'results.json').write_text(json.dumps(result,indent=2))
