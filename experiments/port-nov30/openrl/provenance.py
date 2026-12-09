import hashlib
import json
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parent
base=Path('/data/s2/minseok/vla7')
strict=Path('/data/s2/minseok/fp32-nov29/tasks/strict')
files=[strict/'features.pt',*(strict/f'rl-{m}.pt' for m in ('OpenVLA','RL4VLA','RLinf-VLA','VLA-RFT')),strict/'rl.json',strict/'rl_roll_both.json',strict/'open_update.json']
files += list((root/'strict').glob('*-resident-ir.txt'))
repositories={'OpenVLA':('https://github.com/openvla/openvla',base/'src/openvla'),'RL4VLA':('https://github.com/gen-robot/RL4VLA',base/'src/RL4VLA'),'VLA-RFT':('https://github.com/thu-ml/VLA-RFT',base/'src/VLA-RFT'),'RLinf':('https://github.com/RLinf/RLinf',base/'src/RLinf'),'Tenstorrent Skills':('https://github.com/tenstorrent/skills',Path('/tmp/tt-readiness-skills'))}
result={'refs':{},'files':{},'source_checkpoint':'https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial','demo_corpus':'https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets','previous_code':'https://blackhole-fp32-evidence.dla6415.chatgpt.site/bundles/tasks-source.zip','previous_metrics':'https://blackhole-fp32-evidence.dla6415.chatgpt.site/bundles/tasks-data.zip','skills':['skills/common/tt-review-core','skills/common/tt-test-coverage-review']}
for name,(url,path) in repositories.items():
    raw=subprocess.check_output(['git','remote','get-url','origin'],cwd=path,text=True).strip()
    # Do not store tokens or local mirrors. Use the path after the final github.com/ when available.
    repo=raw.split('github.com/')[-1].removesuffix('.git') if 'github.com/' in raw else None
    source='https://github.com/'+repo if repo and ':' not in repo and '@' not in repo else url
    result['refs'][name]={'source':source,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()}
for f in files:
    result['files'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
result['original_splits']={'supervised':['demo_8 frame24'],'rl':['demo_8, demo_9, demo_11 frames 24 and len-2'],'holdout':['demo_0 through demo_5 frames 24 and len-2 for each of two tasks'],'target':'action at t+1; same preprocessor, language prompt, normalization, quantization as original feature extractor'}
(root/'provenance.json').write_text(json.dumps(result,indent=2))
