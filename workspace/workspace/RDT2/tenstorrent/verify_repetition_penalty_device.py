"""Native repetition penalty versus independent HF scores, including token flips."""
import hashlib
import json
import os
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
from tenstorrent.qwen_decode import repetition_scores
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');reference=base/'repetition_penalty_reference'
    cpu=json.loads((reference/'result.json').read_text());assert cpu['passed']
    assert hashlib.file_digest((reference/'evidence.pt').open('rb'),'sha256').hexdigest()==cpu['evidence_sha256']
    cases=torch.load(reference/'evidence.pt',weights_only=True)
    root=base/'repetition_penalty_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/qwen_decode.py'),Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'cases':[],
        'cpu_reference_result_sha256':hashlib.file_digest((reference/'result.json').open('rb'),'sha256').hexdigest(),
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    assert not device_handles(),device_handles()
    device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        assert device_handles()==[5]
        for c in cases:
            raw=c['raw'];value=ttnn.from_torch(raw.reshape(1,1,1,-1),dtype=ttnn.float32 if raw.dtype==torch.float32 else ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
            scores=repetition_scores(value,c['history'],c['penalty'])
            actual=ttnn.to_torch(scores).reshape_as(c['expected'])
            torch.testing.assert_close(actual,c['expected'],atol=1e-6,rtol=1e-6)
            chosen=ttnn.argmax(ttnn.to_layout(scores,ttnn.ROW_MAJOR_LAYOUT),dim=-1,keepdim=True)
            token=int(ttnn.to_torch(chosen).reshape(-1)[0]);assert token==c['expected_id']
            assert torch.equal(ttnn.to_torch(value).reshape_as(raw),raw)
            report['cases'].append({'kind':c['kind'],'dtype':str(raw.dtype),'penalty':c['penalty'],
                'max_abs':float((actual-c['expected']).abs().max()),'selected_id':token,'raw_id':c['raw_id']})
        report['passed']=True
    finally:
        ttnn.close_mesh_device(device);(root/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
