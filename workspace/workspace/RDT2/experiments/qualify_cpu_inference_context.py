"""Qualify CPU autocast execution contexts on the same saved FM weights/inputs."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import time
from pathlib import Path
import torch
from models.rdt_runner import RDTRunner


def main():
    torch.set_num_threads(16)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/cpu_training_20261108')
    data = torch.load(root / 'corrected_cpu_features.pt', weights_only=True, map_location='cpu', mmap=True)
    cases = [data['train'][0], data['heldout'][5]]
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    model = RDTRunner(config['action_dim'], config['pred_horizon'],
                      {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
                      config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32)
    model.load_state_dict(torch.load(root / 'weights_step_000250.pt', weights_only=True, map_location='cpu', mmap=True), strict=True)
    model.eval(); reference = {}; rows = []
    for name, requires_grad, inference in [('frozen_inference_mode', False, True), ('leaf_inference_mode', True, True),
                                          ('frozen_no_grad', False, False), ('leaf_no_grad', True, False)]:
        model.requires_grad_(requires_grad)
        for index, record in enumerate(cases):
            noise = torch.randn((1, 24, 20), generator=torch.Generator().manual_seed(202611081 + index))
            begin = time.monotonic()
            with (torch.inference_mode() if inference else torch.no_grad()), torch.autocast('cpu', dtype=torch.bfloat16):
                output = model.predict_action(lang_kv_cache=record['cache'], lang_attn_mask=record['mask'],
                                             state_tokens=record['states'], noisy_action=noise)
            seconds = time.monotonic() - begin
            if name == 'frozen_inference_mode': reference[index] = output.clone()
            equal = torch.equal(output, reference[index])
            assert equal and not output.requires_grad
            rows.append({'mode': name, 'key': record['key'], 'seconds': seconds, 'bitwise_equal': equal,
                         'output_requires_grad': output.requires_grad})
    report = {'passed': True, 'scope': __doc__, 'npu_executions': 0, 'cuda_executions': 0,
              'torch_version': torch.__version__, 'cases': rows,
              'timing_limit': 'Single observations under concurrent load, not an isolated speed benchmark',
              'qualification_limit': 'Two recorded frames; no claim of every possible input',
              'source_sha256': hashlib.file_digest(Path(__file__).open('rb'), 'sha256').hexdigest()}
    (root / 'cpu_inference_context_qualification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
