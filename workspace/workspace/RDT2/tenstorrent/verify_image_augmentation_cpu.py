"""Original image_corrupt pixel identity, RNG isolation and fresh-process replay."""
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import copy
import hashlib
import importlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from tenstorrent.image_augmentation import ImageAugmentation
from tenstorrent.shard_data import RobotShardStream


def main(replay=False):
    torch.set_num_threads(1)
    import cv2
    cv2.setNumThreads(1)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/image_augmentation_cpu');root.mkdir(exist_ok=True)
    assets=Path('/data/s2/minseok/rdt2-assets/bimanual_ur5e')
    data=RobotShardStream(sorted((assets/'shards').glob('shard-*.tar')),assets/'instructions.json')
    original=importlib.import_module('data.image_corrupt');template=copy.deepcopy(original.seq)
    augmentation=ImageAugmentation();records=[]
    for index in data.indices(4):
        sample=data[index];image=sample['image']
        for ordinal in [0,1,2,3,10,31,500,10001]:
            torch_state=torch.random.get_rng_state();numpy_state=np.random.get_state();python_state=random.getstate()
            actual=augmentation(image,ordinal)
            assert torch.equal(torch.random.get_rng_state(),torch_state)
            state=np.random.get_state()
            assert state[0]==numpy_state[0] and np.array_equal(state[1],numpy_state[1]) and state[2:]==numpy_state[2:]
            assert random.getstate()==python_state
            assert actual.size==image.size and actual.mode=='RGB'
            array=np.asarray(actual);assert not np.array_equal(array,np.asarray(image))
            digest=hashlib.sha256(array.tobytes()).hexdigest()
            if not replay:
                # Invoke the unchanged upstream function, with explicitly seeded
                # image augmentation RNGs. No model or native outputs enter it.
                seed=(20261105+ordinal)%(2**31)
                original.seq=copy.deepcopy(template);original.seq.seed_(seed)
                for node in original.seq.get_all_children(flat=True):
                    if isinstance(node,original.SplitHalfAffineAugmenter):node.affine_left.seed_((seed+1)%(2**31))
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    expected=original.image_corrupt(image)
                assert np.array_equal(array,np.asarray(expected)),(sample['key'],ordinal)
            records.append({'key':sample['key'],'ordinal':ordinal,'sha256':digest})
    original.seq=template
    assert len(records)==32 and len({r['sha256'] for r in records})==32
    assert not any(n=='ttnn' or n.startswith('ttnn.') or n=='ttml' or n.startswith('ttml.') for n in sys.modules)
    report={'passed':True,'pid':os.getpid(),'scope':__doc__,'cpu_process_npu_access_denied':True,
        'npu_executions':0,'raw_input_preprocessing_only':True,'training_integration_qualified':False,
        'dataset_fingerprint':data.fingerprint,'cases':records,'global_torch_numpy_python_rng_preserved':True}
    if replay:
        parent=json.loads((root/'result.json').read_text())
        assert parent['cases']==records and parent['dataset_fingerprint']==data.fingerprint
        report['fresh_process_exact']=True
        (root/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
    else:
        paths={Path(__file__).resolve(),Path('tenstorrent/image_augmentation.py').resolve(),
            Path('data/image_corrupt.py').resolve(),Path('tenstorrent/shard_data.py').resolve()}
        for module in tuple(sys.modules.values()):
            name=getattr(module,'__file__',None)
            if name and ('python-extras/image-augmentation/' in name or '/PIL/' in name or '/torchvision/transforms/' in name or '/numpy/' in name):
                path=Path(name)
                if path.is_file() and path.suffix in ['.py','.so']:paths.add(path.resolve())
        paths.update(Path('/data/s2/minseok/rdt2-assets/python-extras/image-augmentation/cv2').glob('*.so'))
        report['source_sha256']={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in sorted(paths)}
        report['original_pixel_oracle_exact_cases']=32
        (root/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        subprocess.run([sys.executable,'-c','from tenstorrent.verify_image_augmentation_cpu import main; main(replay=True)'],check=True)
        report['fresh_process_exact']=json.loads((root/'replay.json').read_text())['fresh_process_exact']
        (root/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256','cases']},indent=2))


if __name__=='__main__':main()
