"""Publish a compact primary result as soon as all four updated arms close, independent of supplemental runs."""
import json
from pathlib import Path
from summarize_resident import pair
from resident_ppo import ROOT,save
if __name__=='__main__':
    out={}
    for suite in ('16','300'):
        rows={}
        for tr in ('cpu','xla'):
            for dev in ('cpu','xla'):
                f=f'eval-{tr}-{dev}.json' if suite=='16' else f'author_runs/author-{tr}-trained-{dev}-seed0.json'
                m=json.loads((ROOT/f).read_text())
                v=m.get('rows',m.get('episodes'));rows[(tr,dev)]=v
        out[suite]=dict(arms={f'{t}_{e}':sum(v['success'] for v in rows[t,e]) for t,e in rows},
                  matched_eval_by_train={t:pair(rows[t,'cpu'],rows[t,'xla']) for t in ('cpu','xla')},
                  matched_train_by_eval={e:pair(rows['cpu',e],rows['xla',e]) for e in ('cpu','xla')})
    save('four-arms.json',out)
