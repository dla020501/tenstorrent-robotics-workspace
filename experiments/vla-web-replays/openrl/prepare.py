"""Build a write-isolated capture overlay from the audited experiment entry points."""
from pathlib import Path
from shutil import copyfile
root=Path(__file__).parent.resolve()
orig=Path('/data/s2/minseok/vla7')
archive=Path('/workspace/workspace/outputs/vla7')
src=root/'src'
for name in ('src','generated','downloads'):
    if not (src/name).exists():(src/name).symlink_to(orig/name, target_is_directory=True)
if not (src/'logs').exists():(src/'logs').symlink_to(root/'logs',target_is_directory=True)
for name in ('rl.json','rl_train_replay.json','openvla.json'):
    copyfile(archive/name,root/'outputs'/name)
for name in ('rl_roll.py','openvla_arm.py','openvla_cpuweights.py','openvla_pretrained_cpu.py','official_openvla_hfmatched.py','edge_roll.py','sim_eval.py','sim.py'):
    s=(orig/name).read_text().replace(str(archive),str(root/'outputs'))
    if name=='sim.py':
        s='from capture import EpisodeRecorder\nimport hashlib\n'+s
        s=s.replace('    done=False','    recorder=EpisodeRecorder(sys.argv[3] if len(sys.argv)>3 else None,suite_name,task.language)\n    recorder.frame(obs)\n    done=False')
        s=s.replace('        assert all(', "        if steps==0: initial=hashlib.sha256(b''.join(x.tobytes() for x in (*ims,state))).hexdigest()\n        assert all(")
        s=s.replace('        for i,act in enumerate(acts):','        assert len(acts)==1, "capture assumes a fresh observation every step"\n        for i,act in enumerate(acts):\n            recorder.action(act)')
        s=s.replace('            steps+=1','            recorder.frame(obs)\n            steps+=1').replace("    conn.send(('done'", "    recorder.finalize(done,steps,initial)\n    conn.send(('done'")
    if name=='rl_roll.py':s=s.replace("path,'libero_spatial'],env=env", "path,'libero_spatial',k[0]+'-'+k[1]],env=env")
    if name=='official_openvla_hfmatched.py':s=s.replace("cache=root/'generated/official-openvla-retry'", "cache=root.parent/'native-cache'")
    (src/name).write_text(s)
