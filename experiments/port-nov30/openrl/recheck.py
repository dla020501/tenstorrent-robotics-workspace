"""Recompute public summary scores from per-token records using Python's standard library."""
from pathlib import Path
from collections import Counter
from statistics import mean
import hashlib
import json
import math
root=Path(__file__).resolve().parent
for filename,metrics_name in [('heldout-frame-scores.json','holdout-metrics.json'),('extended-frame-scores.json','extended-metrics.json')]:
    if not (root/filename).is_file():continue
    scores=json.loads((root/filename).read_text())
    metrics=json.loads((root/metrics_name).read_text())
    for method,values in scores['heads'].items():
        for group,record in metrics['results'][method].items():
            idx=[i for i,f in enumerate(scores['frames']) if f['group']==group]
            base=scores['heads']['original/none']
            nll=lambda group_values: -mean(n for i in idx for n in group_values[i]['full_vocab_target_logp'])
            correct=sum(our==target for i in idx for our,target in zip(values[i]['greedy_ids'],scores['frames'][i]['token_ids']))
            changed=sum(our!=prior for i in idx for our,prior in zip(values[i]['greedy_ids'],base[i]['greedy_ids']))
            assert abs(nll(values)-record['full_vocab_token_CE'])<1e-10
            assert abs(nll(values)-nll(base)-record['delta_CE_from_original'])<1e-10
            assert correct==record['teacher_forced_top1_correct'] and changed==record['teacher_forced_top1_changed']
            if group!='train-replay-control':assert all(scores['frames'][i]['demo'] not in (8,9,11) for i in idx)
    print(filename,len(scores['heads']),'heads',Counter(v['group'] for v in scores['frames']))
for file in ['training-replay.json','training-supervised.json','npu-holdout.json','npu-rollout.json']:
    if not (root/file).exists():continue
    v=json.loads((root/file).read_text())
    for ep in ['device_before','device_after']:
        assert v[ep]['actual_node']=='/dev/tenstorrent/21'
        assert all(v[ep][k]['current_link_width']=='8' for k in ['endpoint','upstream_port'])
    if file=='training-supervised.json':assert all(v['weights_match_original_run_bitwise'].values())
