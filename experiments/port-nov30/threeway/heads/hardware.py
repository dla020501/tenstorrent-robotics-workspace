from pathlib import Path
import json,os
def attest_worker(root):
 out=root/'hardware.json'
 if out.exists() and json.loads(out.read_text()).get('worker_pid')==os.getpid():return
 records={}
 for fd in Path('/proc/self/fd').glob('*'):
  try: node=os.readlink(fd)
  except FileNotFoundError: continue
  if not node.startswith('/dev/tenstorrent/'):continue
  dev=os.stat(fd).st_rdev
  sysdev=Path(f'/sys/dev/char/{os.major(dev)}:{os.minor(dev)}').resolve(strict=True)
  ep=next(x for x in sysdev.parents if (x/'current_link_width').exists())
  records[node]=[{'bdf':p.name,'width':(p/'current_link_width').read_text().strip(),'speed':(p/'current_link_speed').read_text().strip()} for p in (ep,ep.parent)]
 expected='/dev/tenstorrent/'+os.environ.get('EXPECT_NODE','5')
 assert set(records)=={expected},records
 assert all(x['width']=='8' and x['speed'].startswith('32.0 GT/s') for x in records[expected]),records
 out.write_text(json.dumps(dict(worker_pid=os.getpid(),selector=os.environ['TT_VISIBLE_DEVICES'],links=records)))
