"""Resolve an open Tenstorrent device fd to its PCI endpoint and upstream port."""
import os
import json
from pathlib import Path
from datetime import datetime,timezone

def check(pid="self"):
    node=int(os.environ['EXPECTED_TT_NODE'])
    width=int(os.environ['EXPECTED_TT_WIDTH'])
    requested=f'/dev/tenstorrent/{node}'
    fds={str(p.resolve()) for p in Path(f'/proc/{pid}/fd').iterdir() if str(p.resolve()).startswith('/dev/tenstorrent/')}
    assert fds=={requested},(fds,requested)
    rdev=os.stat(requested).st_rdev
    ep=Path(f'/sys/dev/char/{os.major(rdev)}:{os.minor(rdev)}').resolve().parents[1]
    def read(p):
        r={k:(p/k).read_text().strip() for k in ('current_link_width','current_link_speed','max_link_width','max_link_speed')}
        assert r['current_link_width']==str(width) and r['current_link_speed'].startswith('32.0 GT/s'),(p,r)
        return {'bdf':p.name,**r}
    return {'at':datetime.now(timezone.utc).isoformat(),'kernel_boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'selector':os.environ['TT_VISIBLE_DEVICES'],'actual_node':requested,'endpoint':read(ep),'upstream_port':read(ep.parent)}
