import hashlib
import json
from pathlib import Path

run = Path(__file__).resolve().parent
archive = Path('/data/s2/minseok/vla7')
paths = {
    'act_pretrained': archive/'downloads/act_aloha_sim_transfer_cube_human/model.safetensors',
    'act_device_1200_head': archive/'generated/act_device_trained.pt',
    'diffusion_pretrained': archive/'downloads/diffusion_pusht/model.safetensors',
    'flow_2_cpu': archive/'downloads/flow-trained-cpu.pt', 'flow_2_tt': archive/'downloads/flow-trained-tt.pt',
    'flow_128_cpu': archive/'generated/flow-extended-cpu.pt','flow_128_tt':archive/'generated/flow-extended-tt.pt',
    'smol_1000': Path('/workspace/workspace/outputs/posttrain_libero/checkpoints/step_001000/pretrained_model/model.safetensors'),
}
out={}
for k,p in paths.items():
    with p.open('rb') as f:
        out[k]={'path':str(p), 'sha256':hashlib.file_digest(f,'sha256').hexdigest(),'bytes':p.stat().st_size}
(run/'records/checkpoint_sha256.json').write_text(json.dumps(out,indent=2))
