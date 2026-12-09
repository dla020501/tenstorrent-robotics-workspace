"""Device-denied comparison of official buffer/cast metadata boundaries."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
from pathlib import Path
import torch
from transformers import Qwen2_5_VLConfig
from tenstorrent.official_recipe_metadata import prepare_official_metadata
from tenstorrent.qwen_metadata import prepare_metadata


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    cases=torch.load(root/'official_rotary_reference.pt',weights_only=True)
    config=Qwen2_5_VLConfig.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',local_files_only=True)
    rows=[]
    for case in cases:
        text,vision=prepare_official_metadata(config,case['raw'])
        old_text,old_vision=prepare_metadata(config,case['raw'])
        comparisons={'positions':(text['position_ids'],case['positions']),
            'window':(vision['window_index'],case['window']),'cu_window':(vision['cu_window_seqlens'],case['cu_window'])}
        for key in ['cos','sin']:
            comparisons['text_'+key]=(text[key],case['text_'+key])
            comparisons['vision_'+key]=(vision[key],case['vision_'+key])
        row={'sample':case['sample'],'corrected_bitwise_equal':{name:torch.equal(a,b) for name,(a,b) in comparisons.items()},
            'legacy_text_cos_max_abs':float((old_text['cos'].float()-case['text_cos'].float()).abs().max()),
            'legacy_vision_cos_max_abs':float((old_vision['cos'].float()-case['vision_cos'].float()).abs().max())}
        rows.append(row)
    report={'passed':all(all(row['corrected_bitwise_equal'].values()) for row in rows),'CPU_process_NPU_access_denied':True,
        'NPU_executions':0,'reference':'actual Transformers4.51.3 modules after .to(BF16), same real input positions',
        'candidate':'official_recipe_metadata.py, native host metadata; Transformer5.19.0/Torch2.14.1',
        'cases':rows,'scope':'position/window/sin/cos metadata only; learned NPU features and training still require execution'}
    (root/'official_rotary_metadata_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True);assert report['passed']


if __name__=='__main__':main()
