"""Stage dependency-linked research scripts without touching the previous trials."""
from pathlib import Path
import shutil
here=Path(__file__).resolve().parent
old=Path('/data/s2/minseok/fp32-nov29/policies-b')
for d in ('logs','clips','results','generated','octo','groot','dream','smol','public'):
 (here/d).mkdir(exist_ok=True)
for key in ('build','src','downloads','tokens','dreamrun'):
 if not (here/key).exists():(here/key).symlink_to(old/key,target_is_directory=True)
for name in ['run.sh','worker.py','vector_backend.py','record.py','sim.py','sim_eval.py','libero_client.py','dream_save.py','smol_matched.py','smol_full_expert.py','fast_worker.py']:
 shutil.copy2(old/name,here/name)
shutil.copy2(old/'fp32loss/residual_policy.py',here/'residual_policy.py')
shutil.copy2(old/'provenance.json',here/'previous-provenance.json')
def update(f,a,b):
 p=here/f;s=p.read_text();assert a in s;p.write_text(s.replace(a,b))
update('run.sh','if [[ "$1" = smol_matched.py','if [[ "$1" = smol_gain.py || "$1" = smol_matched.py')
update('sim.py',"import pathlib,sys","import os,pathlib,sys")
update('sim.py','suite.get_task_init_states(0)[0]','suite.get_task_init_states(0)[int(cmd[1])]')
update('worker.py','c.send(val)',"""if not (root/'links.json').exists():
                node=Path('/dev/tenstorrent/29')
                s=node.stat()
                pci=(Path('/sys/dev/char')/f'{os.major(s.st_rdev)}:{os.minor(s.st_rdev)}'/'device').resolve()
                opened={os.readlink(f) for f in Path('/proc/self/fd').glob('*') if f.exists() and os.readlink(f).startswith('/dev/tenstorrent/')}
                link=[dict(bdf=x.name,width=(x/'current_link_width').read_text().strip(),speed=(x/'current_link_speed').read_text().strip()) for x in [pci,pci.parent]]
                assert opened=={str(node)} and os.environ['TT_VISIBLE_DEVICES']=='21' and all(x['width']=='8' and x['speed'].startswith('32') for x in link)
                (root/'links.json').write_text(json.dumps(dict(selector=21,opened=sorted(opened),link=link)))
            c.send(val)""")
update('residual_policy.py','port=14900+','port=int(os.environ.get("EXPERT_PORT_BASE","26940"))+')
