"""Stream binary and data checksums without loading checkpoints into memory."""
from pathlib import Path
import hashlib,json,subprocess
R=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
names={'groot':next((R/'downloads').glob('gr00tn1d5-libero-object-gguf/*.gguf')),'octo':next((R/'downloads').glob('octo-small-libero-gguf/*.gguf')),'dream':R/'downloads/DreamVLA/libero_obj_94.pth','smol':Path('/workspace/workspace/outputs/posttrain_libero/checkpoints/step_001000/pretrained_model/model.safetensors'),'dream_mae':R/'downloads/dream-frozen/mae_pretrain_vit_base.pth','spatial_demo':next(Path('/data/libero/libero_spatial').glob('*between*ramekin*')),'object_demo':next(Path('/data/libero/libero_object').glob('*alphabet*'))}
names['dream_clip']=R/'dreamrun/checkpoints/clip/ViT-B-32.pt'
out={k:dict(path=str(p.resolve()),sha256=digest(p),bytes=p.stat().st_size) for k,p in names.items()}
for k,p in [('groot_code',R/'src/Isaac-GR00T'),('octo_code',R/'src/octo'),('runtime_gguf',R/'src/vla.cpp'),('dream_code',R/'src/DreamVLA'),('smol_code',Path('/workspace/workspace/third_party/lerobot')),('libero',Path('/workspace/workspace/third_party/LIBERO'))]:
    def git(*v):return subprocess.check_output(['git','-C',p,*v],text=True).strip()
    out[k]=dict(repo=git('remote','get-url','origin'),commit=git('rev-parse','HEAD'))
out['tenstorrent_skills']={'repo':'https://github.com/tenstorrent/skills','commit':'fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3','skills':['plugins/tt-model-bringup/skills/tt-device-usage','skills/models/tt-precision-review']}
(R/'provenance.json').write_text(json.dumps(out,indent=2)+'\n')
