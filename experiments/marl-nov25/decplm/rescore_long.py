"""Apply the same non-author geometric criterion to October 64-iteration PPO controls."""
import json
from pathlib import Path
from rescore_history import trial
from decplm_mujoco.paths import OUTPUTS
p=OUTPUTS/'reproduction'; w=Path(__file__).resolve().parent
prior=json.loads((p/'native_contract_v3_training_summary.json').read_text())
results={}
for d in sorted((p/'evaluation_batches').glob('20261016-native-v3-*-cpu-32')):
    batch=json.loads((d/'batch.json').read_text())
    rows=[trial(e) for e in sorted(d.glob('episode-*'))]
    assert len(rows)==32
    results[d.name]=dict(checkpoint_sha256=batch['checkpoint_sha256'],seed_start=min(r['seed'] for r in rows),n=32,
        successes=sum(r['success'] for r in rows),sustained_lift=sum(r['sustained'] for r in rows),robot_failures=sum(r['robot_failure'] for r in rows),
        pooled_tracking=batch['summary']['pooled_metrics'],per_seed=rows)
out={'context':'2026-10-16 stored independent CPU PhysX trajectories, freshly rescored using identical criterion. Each training run had 8 environments, 64 PPO iterations, 16 full training episodes in total. Evaluation on CPU; does not isolate policy inference on NPU.',
     'training':prior['training_runs'],'results':results}
(w/'historical-long-rescore.json').write_text(json.dumps(out,indent=2))
