"""Inspect observation conditioning around the scripted gripper timing switch."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def main():
    torch.set_num_threads(4)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/cpu_training_20261108')
    data = root.parent / 'three_hour_20261108/short_yaw_run/sim_dataset'
    features = torch.load(root / 'corrected_cpu_features.pt', map_location='cpu', weights_only=True, mmap=True)
    rows = []
    for split, records in features.items():
        seeds = sorted({row['meta']['sim_seed'] for row in records})
        for seed in seeds:
            first = next(row for row in records if row['key'] == f'{seed:03d}_0096')
            second = next(row for row in records if row['key'] == f'{seed:03d}_0120')
            equal = all(torch.equal(a, b) for x, y in zip(first['cache'], second['cache']) for a, b in zip(x, y))
            squared_difference = sum(float((a.float() - b.float()).square().sum())
                                     for x, y in zip(first['cache'], second['cache']) for a, b in zip(x, y))
            squared_scale = sum(float(a.float().square().sum()) for pair in first['cache'] for a in pair)
            image_a = np.asarray(Image.open(data / first['key'] / 'image.jpg')).astype(np.float32)
            image_b = np.asarray(Image.open(data / second['key'] / 'image.jpg')).astype(np.float32)
            rows.append({'split': split, 'seed': seed, 'steps': [96, 120],
                         'cached_kv_bitwise_equal': equal, 'cached_kv_relative_l2_difference': (squared_difference / squared_scale) ** .5,
                         'image_pixel_mean_abs_difference': float(np.abs(image_a - image_b).mean()),
                         'state_and_mask_equal': torch.equal(first['states'], second['states']) and torch.equal(first['mask'], second['mask']),
                         'target_mean_gripper_widths_m': [first['actions'][..., [9, 19]].mean(dim=(0, 1)).tolist(),
                                                        second['actions'][..., [9, 19]].mean(dim=(0, 1)).tolist()]})
    report = {'completed': True, 'scope': __doc__, 'npu_executions': 0, 'cuda_executions': 0,
              'teacher_rule': 'worker.expert_chunk uses absolute step:open before120,closed from120; elapsed time is not a policy input',
              'interpretation_limit': 'Near-similar observations alone do not prove impossible learning; exact cache equality would establish identical FM conditioning',
              'pairs': rows, 'audit_source_sha256': hashlib.file_digest(Path(__file__).open('rb'), 'sha256').hexdigest()}
    (root / 'demonstration_condition_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
