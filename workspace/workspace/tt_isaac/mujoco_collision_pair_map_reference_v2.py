"""Verify provider-local pair IDs against the original broadphase pair table."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 root=DATA/'decplm/mujoco-adaptive';folder=root/'collision-pair-map-v2';folder.mkdir(exist_ok=True);path=folder/'reference.json'
 if path.exists():raise FileExistsError(path)
 p=root/'batch16-dd-broadcast-v1/audit.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);sources={**a['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 def read(path):sources[str(path)]=digest(path);return read_json(path)
 def array(path,key):
  sources[str(path)]=digest(path)
  with np.load(path) as z:return z[key].copy()
 providers={}
 def add(name,meta):
  assert name not in providers;providers[name]=meta[:,:2].astype(np.int32)
 for spec in read(root/'cad-extended-scene-v1/contract.json')['groups']:
  meta=array(root/'cad-extended-scene-v1'/(spec['family']+'-metadata.npz'),'packed');add(spec['group'],meta[spec['start']:spec['stop']])
 for name in ('nativeccd-noc-scene-v1','cad-legacy-scene-v1','nativeccd-scene-v1','nativeccd-box-scene-v1'):
  contract=read(root/name/'contract.json');meta=array(root/name/'metadata.npz','packed');seen=set()
  for spec in contract['cases']:
   if spec['group'] in seen:continue
   seen.add(spec['group']);add(spec['group'],meta[spec['start']:spec['stop']])
 for g,metadata_path in [('g0','cplane-v1/case-0.npz'),('g14','cbox-scene-v1/layout.npz'),('g5','batch-sphere-v1/plane-metadata.npz'),('g19','batch-sphere-v1/box-metadata.npz')]:add(g,array(root/metadata_path,'metadata'))
 for name in ('batch-extra-contacts-v1','batch16-extra-contacts-v1','batch16-control-extra-v1'):
  for spec in read(root/name/'reference.json')['groups']:add(spec['group'],array(root/name/(spec['group']+'-metadata.npz'),'packed'))
 assert len(providers)==57
 broad=DATA/'decplm/mujoco-broadphase/fused-v1';pairs=array(broad/'metadata.npz','pairs');groups=array(broad/'metadata.npz','pair_groups');margin=array(broad/'metadata.npz','margin')
 lookup={tuple(sorted(map(int,pair))):i for i,pair in enumerate(pairs)};assert len(lookup)==2402
 schema=read(DATA/'decplm/runtime/schema.json')['groups'];maps={};records=[]
 for g,ids in providers.items():
  index=next(i for i,v in enumerate(schema) if v['id']==g);assert len(ids)==schema[index]['pair_count']
  indices=np.array([lookup[tuple(sorted(map(int,pair)))] for pair in ids],np.int32)
  assert len(set(indices))==len(indices) and np.all(groups[indices]==index)
  assert set(indices)==set(np.flatnonzero(groups==index))
  maps[g]=indices;records.append(dict(group=g,pairs=len(indices),same_pair_order=bool(np.array_equal(indices,np.flatnonzero(groups==index)))))
 out=folder/'mapping.npz';np.savez_compressed(out,**maps)
 ref=read(broad/'reference.json');selected=active=0;counts=np.bincount(groups,minlength=185)
 for case in ref['cases']:
  p=Path(case['file']);assert digest(p)==case['sha256'];sources[str(p)]=case['sha256']
  with np.load(p) as z:selected+=int(counts[z['groups'].astype(bool)].sum());active+=int(z['pairs'].sum())
 write_json(path,dict(passed=True,sources_sha256=sources,records=records,providers=57,provider_pairs=sum(len(v) for v in maps.values()),broadphase_pairs=2402,margin=float(margin),outputs_sha256={out.name:digest(out)},recorded_poses=len(ref['cases']),group_selected_pairs=selected,active_pairs=active,active_fraction=active/selected,scope='Static pair-index mapping and recorded broadphase sparsity only. Pair-level skipping correctness/performance not yet verified.',checked_at=now()))
 print('PAIR_MAP_PASS',len(providers),sum(len(v) for v in maps.values()),active,selected,flush=True)
if __name__=='__main__':main()
