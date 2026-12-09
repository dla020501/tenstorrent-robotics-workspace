"""Close only this study's CPU simulator once an optimized repetition completed with the same held-out output."""
import json,sys,signal,os
from pathlib import Path
work=Path(__file__).resolve().parent
out=Path('/workspace/workspace/outputs/vla7')
for slow,fast in [('qkfix','cachedreset'),('ropefix','ropefix_fast'),('tokenfix','tokenfix_fast')]:
    s=out/('official_openvla_'+slow+'.json');f=out/('official_openvla_'+fast+'.json')
    if not f.exists() or not s.exists():continue
    a,b=json.load(s.open()),json.load(f.open())
    if 'success' not in b or 'success' in a or 'heldout_action' not in a:continue
    assert a['heldout_action']==b['heldout_action']
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            cmd=(proc/'cmdline').read_bytes().split(b'\x00')
            if len(cmd)<3 or not cmd[0].endswith(b'/.venv/bin/python') or cmd[1:3]!=[b'-u',('official_openvla_'+slow+'.py').encode()]:continue
            if proc.joinpath('cwd').resolve()!=work/'generated/official-openvla-retry':continue
            children=(proc/'task'/proc.name/'children').read_text().split()
            for pid in children:
                c=Path('/proc')/pid;argv=(c/'cmdline').read_bytes().split(b'\x00')
                if len(argv)>3 and argv[0].endswith(b'rollout-sim-venv/bin/python') and argv[1]==bytes(work/'sim.py') and argv[3]==b'libero_spatial':
                    print(f'{slow} replaced by {fast}: identical fixed action; complete matched episode {b["steps"]} steps. Stopped CPU simulation child {pid}, native device process returns via socket disconnect.',flush=True)
                    os.kill(int(pid),signal.SIGTERM)
        except FileNotFoundError:continue
