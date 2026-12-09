from pathlib import Path
from datetime import datetime,timezone
import json,statistics,hashlib
D=Path(__file__).resolve().parent
O=D.parent/'latency-survey'
E=Path('/workspace/workspace/outputs/vla-web/dist/brief/evidence')
meta=[]
def load(p):return json.loads(p.read_text())
def att(d,w):
 assert int(d['current_link_width'])==w and d['current_link_speed']=='32.0 GT/s PCIe'
for f,w,fileprev in [('results.json',8,'results.json'),('control-x1.json',1,'results.json')]:
 rows=load(D/'native'/f)['results'];old=load(O/'native'/fileprev)['results']
 for k,r in rows.items():
  assert r['inputs']==old[k]['inputs']
  assert r.get('weight_sha256')==old[k].get('weight_sha256')
  assert r['error_against_timed_cpu']==old[k]['error_against_timed_cpu'] and r['host_matches_resident']
  for marker in ['link_before','link_after']:
   v=r[marker];att(v['endpoint'],w);att(v['upstream_port'],w)
   assert v['actual_node']==('/dev/tenstorrent/5' if w==8 else '/dev/tenstorrent/15')
 representative=rows['openvla_vocab']
 meta.append({'group':'Native TTNN incl. OpenVLA','width':w,'total_snapshots':len(rows)*2,'before':representative['link_before'],'after':representative['link_after']})
policy=load(D/'policy/policy-latency.json')
checks=sorted((D/'policy/link').glob('*_tt_b*-*.json'))
for p in checks:
 j=load(p);assert not j['errors'] and j['process_runtime_fds'] and all(val['node']=='/dev/tenstorrent/13' for val in j['process_runtime_fds'].values())
 for link in j['negotiated'].values():att(link,8)
assert len(checks)==24
meta.append({'group':'MAPush','width':8,'total_snapshots':len(checks),'before':load(D/'policy/link/vector_tt_b1-before.json'),'after':load(D/'policy/link/vector_tt_b1-after.json')})
for name,files in [('grid_sample',['vision/pcie-torch_xla.jsonl','vision/pcie-ttnn082.jsonl']),('ACT output-layer update',['update/pcie-act.jsonl'])]:
 rows=[json.loads(line) for f in files for line in (D/f).read_text().splitlines()]
 only=[r for r in rows if r['require_open']]
 for r in rows:att(r['upstream'],8);att(r['endpoint'],8);assert r['valid']
 for r in only:assert set(r['device_fds'].values())=={'/dev/tenstorrent/29'}
 meta.append({'group':name,'width':8,'total_snapshot_count':len(rows),'in_process_required_snapshots':len(only),'before':only[0],'after':only[-1]})
for r in load(D/'attention/link-proof.json'):
 proof=load(D/'attention'/r['proof']);assert proof['validated_complete']
 assert len(r['open_fds_before_after_measurement'])==2 and min(r['open_fds_before_after_measurement'])>0
 assert r['negotiated_width'] in (1,8) and r['speed']=='32.0 GT/s PCIe'
 meta.append({'group':'SDPA ABBA',**r})
(E/'x8-links.json').write_text(json.dumps({'date_utc':'2026-11-29','method':'Representative in-process snapshots, selected actual PCI device nodes and port checks; full snapshots and raw timed samples in latency-x8-replay.zip. The previous non-contemporaneous x1 controls in the tables have runtime FD logs but negotiated width for those previous runs was read after completion.','groups':meta},indent=2))
