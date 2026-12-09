"""Label completed arithmetic separately from its numerical and research interpretation."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
r=D/'results'
def annotate(name,**fields):
 p=r/(name+'.json');rec=json.loads(p.read_text());rec.update(fields);p.write_text(json.dumps(rec,indent=2,allow_nan=False))
for name in ['dream-full-native-type-fix','dream-full-native-type-fix-fp32']:
 p=r/(name+'.json')
 if p.exists():
  data=json.loads(p.read_text());raw=json.loads((r/'dream-full-cpu-type-fix.json').read_text());
  if data.get('loss',0)>1e30:
   assert raw['random_calls']==data['random_calls'];annotate(name,numerical_verdict='Failed matched training-loss check: finite value near FP32 maximum, with four CPU/NPU random tensor hashes identical.',gradient_status='zero gradient norm' if 'grad_l2' in data else 'No usable last-layer gradient in this attempt. Inspect raw error and compiler log.')
p=r/'dexvla-author-native.json'
if p.exists():
 raw=json.loads(p.read_text());
 if raw.get('training',{}).get('loss',0)>1e30:annotate('dexvla-author-native',numerical_verdict='Native training returned finite loss >1e38 and zero last-head gradient. CUDA-hardcoded sampling failed independently; ordinary CPU FP32 training had a dtype error. Native RNG not portably matched in this additional decoder test.')
if 'Out of Memory: Not enough space to allocate' in (D/'logs/dex-author-divla-native').read_text():
 line=next(l for l in (D/'logs/dex-author-divla-native').read_text().splitlines() if l.startswith('Out of Memory: Not enough space'))
 annotate('divla-author-native',native_runtime_error=line,failed_stage='native training, last-head gradient synchronization')
(r/'divla-original-error.log').write_text('\n'.join(l[:1100] for l in (D/'logs/dex-author-divla-native').read_text().splitlines() if l.startswith('Out of Memory:') or l.strip().startswith('noisy_action = torch.randn('))+'\n')
(r/'dream-original-error.log').write_text('\n'.join(l[:300] for l in (D/'logs/dream-full-native').read_text().splitlines() if 'line 649, in forward' in l or l.strip().startswith('text_feature = text_feature.type') or 'ValueError: invalid type:' in l)+'\n')
