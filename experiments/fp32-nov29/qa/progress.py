from pathlib import Path
import datetime,json,sys
site=Path('/workspace/workspace/outputs/blackhole-fp32-evidence')
sys.path.insert(0,str(site))
from measurements import data_for,load
from catalog import studies
base=Path('/data/s2/minseok/fp32-nov29')
rows=[data_for(s,c) for s,c in studies.items()]
print(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
for r in rows:
    if r['slug'] in ['mapush','decplm']:print(r['name'],[(x['success'],x['total']) for x in r['arms']]);continue
    print(r['name'],f"mae={r['mae']:.3g}" if r['mae'] is not None else 'mae=?',','.join(f"{x['success']}/{x['total']}" for x in r['arms']))
rl=load(base/'tasks/strict/rl_roll_both.json')
print('shared OpenVLA physical step',rl.get('steps_processed'),'/ 250, reported episodes',len(rl.get('rollouts',[])))
print('Smol full-expert arms reported',len(load(base/'policies-b/artifacts/smol_full.json').get('rollouts',[])))
print('Human motion',len(load(base/'policies-c/records/human-motion-roll.json')),'decplm videos',len(list((base/'decplm/rollouts').glob('*/*/evaluation.mp4'))))
