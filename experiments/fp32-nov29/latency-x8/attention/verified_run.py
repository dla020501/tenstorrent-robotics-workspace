"""Run the unmodified benchmark. Check Linux device identity & negotiated PCIe link outside timed calls."""
import argparse
import hashlib
import json
import os
import re
import runpy
import sys
import time
from pathlib import Path

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--trial',required=True)
p.add_argument('--selector',type=int,required=True)
p.add_argument('--minor',type=int,required=True)
p.add_argument('--bdf',required=True)
p.add_argument('--upstream-bdf',required=True)
p.add_argument('--width',type=int,required=True)
a=p.parse_args()
trial=root/a.trial
trial.mkdir(exist_ok=True)
expected_sha='8245df5ec9dc0e876d269649fe3d2cbcc19e69918d86f25866fb7af0bddf367c'
assert hashlib.sha256((root/'bench.py').read_bytes()).hexdigest()==expected_sha
# The frozen benchmark writes next to __file__. Execute a byte-identical copy in this trial.
entry=trial/'bench.py'
entry.write_bytes((root/'bench.py').read_bytes())
node=Path('/dev/tenstorrent')/str(a.minor)
kclass=Path(f'/sys/class/tenstorrent/tenstorrent!{a.minor}')
rootdev=(kclass/'device').resolve()
assert rootdev.name==a.bdf and rootdev.parent.name==a.upstream_bdf
assert os.environ.get('TT_VISIBLE_DEVICES')==str(a.selector)==os.environ.get('TT_METAL_VISIBLE_DEVICES')
assert sorted(os.sched_getaffinity(0))==[56,57,58,59]

def time_iso():
    return time.strftime('%Y-%m-%dT%H:%M:%S',time.gmtime())+'Z'

record=dict(pid=os.getpid(),trial=a.trial,selector=a.selector,expected_minor=a.minor,expected_endpoint=a.bdf,expected_upstream=a.upstream_bdf,expected_width=a.width,benchmark_sha256=expected_sha,expected_char_device_major_minor=[os.major(node.stat().st_rdev),os.minor(node.stat().st_rdev)],cpu_affinity=sorted(os.sched_getaffinity(0)),cmdline=Path('/proc/self/cmdline').read_bytes().decode().replace('\0',' ').strip(),snapshots=[],validated_complete=False)

def save():
    (trial/'proof.json').write_text(json.dumps(record,indent=2)+'\n')

def snapshot(phase,require_fd):
    def attrs(path,keys):
        return {k:(path/k).read_text().strip() for k in keys if (path/k).is_file()}
    def pci(path):
        return dict(bdf=path.name,sysfs=str(path),**attrs(path,['current_link_speed','current_link_width','max_link_speed','max_link_width','vendor','device','subsystem_vendor','subsystem_device','revision','numa_node']))
    fds=[]
    for f in sorted(Path('/proc/self/fd').iterdir(),key=lambda k:int(k.name)):
        try:
            target=os.readlink(f)
            if not re.fullmatch(r'/dev/tenstorrent/[0-9]+',target):continue
            st=f.stat();fds.append(dict(fd=int(f.name),target=target,major=os.major(st.st_rdev),minor=os.minor(st.st_rdev),sysfs=str(Path(f'/sys/dev/char/{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}').resolve())))
        except FileNotFoundError:continue
    temp=next(iter((rootdev/'hwmon').glob('hwmon*')),None)
    out=dict(phase=phase,utc=time_iso(),monotonic_ns=time.monotonic_ns(),pid=os.getpid(),endpoint=pci(rootdev),upstream=pci(rootdev.parent),open_kmd_fds=fds,tt_sysfs=attrs(kclass,['tt_card_type','tt_fw_bundle_ver','tt_aiclk','tt_therm_trip_count']),hwmon=attrs(temp,['temp1_input','power1_input']) if temp else {})
    record['snapshots'].append(out);save()
    assert all(v['current_link_speed']=='32.0 GT/s PCIe' and int(v['current_link_width'])==a.width for v in (out['endpoint'],out['upstream'])), f'PCIe link mismatch at {phase}: {out}'
    if require_fd:
        assert {x['target'] for x in fds}=={str(node)}, f'Unexpected open TT KMD nodes: {fds}'
        assert all([x['major'],x['minor']]==record['expected_char_device_major_minor'] and a.bdf in x['sysfs'] for x in fds)

snapshot('before_open',False)
import ttnn
open_device=ttnn.open_mesh_device
close_device=ttnn.close_mesh_device

def checked_open(*args,**kwargs):
    dev=open_device(*args,**kwargs)
    snapshot('after_open_before_benchmark',True)
    return dev

def checked_close(dev):
    snapshot('after_benchmark_before_close',True)
    close_device(dev)
    snapshot('after_close',False)

ttnn.open_mesh_device=checked_open
ttnn.close_mesh_device=checked_close
sys.argv=[str(entry)]
try:
    runpy.run_path(str(entry),run_name='__main__')
    assert [s['phase'] for s in record['snapshots']]==['before_open','after_open_before_benchmark','after_benchmark_before_close','after_close']
    record['validated_complete']=True
finally:
    save()
