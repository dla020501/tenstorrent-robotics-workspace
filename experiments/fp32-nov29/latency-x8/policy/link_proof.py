"""Attest the negotiated endpoint/parent link and the current TT process device files."""
import hashlib
import json
import os
from pathlib import Path
from time import time_ns

ROOT=Path(__file__).resolve().parent
ENDPOINT='0000:46:00.0'
PARENT='0000:40:01.6'
DEVICE_NODE='/dev/tenstorrent/13'

def link_snapshot(tag,stage,device_required=True,expected_boot=None):
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    fdlist={}
    for fd in Path('/proc/self/fd').iterdir():
        try: target=os.readlink(fd)
        except FileNotFoundError: continue
        if target.startswith('/dev/tenstorrent/'):
            char=os.stat(fd).st_rdev
            entry=Path(f'/sys/dev/char/{os.major(char)}:{os.minor(char)}').resolve(strict=True)
            fdlist[fd.name]={'node':target,'pci_path':str(entry),'device':f'{os.major(char)}:{os.minor(char)}'}
    endpoint=Path('/sys/bus/pci/devices',ENDPOINT).resolve(strict=True)
    parent=endpoint.parent
    negotiated={}
    for port in (endpoint,parent):
        negotiated[port.name]={k:(port/k).read_text().strip() for k in ('current_link_width','current_link_speed','max_link_width','max_link_speed','vendor','device')}
    m=Path(DEVICE_NODE).stat().st_rdev
    resolved=Path(f'/sys/dev/char/{os.major(m)}:{os.minor(m)}').resolve(strict=True)
    record=dict(tag=tag,stage=stage,time_unix_ns=time_ns(),process_id=os.getpid(),boot_id=boot,
                selector=os.environ.get('TT_VISIBLE_DEVICES'),metal_selector=os.environ.get('TT_METAL_VISIBLE_DEVICES'),
                requested_node=DEVICE_NODE,character_sysfs=str(resolved),
                negotiated=negotiated,process_runtime_fds=fdlist)
    errors=[]
    if expected_boot and boot!=expected_boot:errors.append('boot changed')
    if (ROOT/'link/run-boot.txt').read_text().strip()!=boot:errors.append('suite boot mismatch')
    if device_required:
        if record['selector']!='13' or record['metal_selector']!='13':errors.append('device selector mismatch')
        nodes={f['node'] for f in fdlist.values()}
        if nodes!={DEVICE_NODE}:errors.append('actual open runtime nodes '+repr(nodes))
        if any(ENDPOINT not in Path(f['pci_path']).parts for f in fdlist.values()):errors.append('runtime character device maps to different endpoint')
    if ENDPOINT not in resolved.parts or parent.name!=PARENT:errors.append('endpoint/parent topology mismatch')
    if any(p['current_link_width']!='8' or p['current_link_speed'].split()[:2]!=['32.0','GT/s'] for p in negotiated.values()):
        errors.append('endpoint/parent negotiated speed or width mismatch')
    record['errors']=errors
    (ROOT/'link'/f'{tag}-{stage}.json').write_text(json.dumps(record,indent=2)+'\n')
    if errors:raise RuntimeError('hardware attestation failed: '+', '.join(errors))
    return record
