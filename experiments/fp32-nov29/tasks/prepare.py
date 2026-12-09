from pathlib import Path
root=Path(__file__).parent
study=Path('/data/s2/minseok/vla7')
old=Path('/data/s2/minseok/vla-web-replays/robot')
def save(name,s):
    (root/name).write_text(s.replace('from tt_smolvla.tt_backend import TTBackend,TTLinear','from vector_backend import TTBackend,TTLinear').replace('from tt_smolvla.tt_backend import TTLinear,TTBackend','from vector_backend import TTLinear,TTBackend'))
for arch in ['act','diffusion']:
    s=(old/(arch+'_capture.py')).read_text().replace("work=Path('/data/s2/minseok/vla-web-replays/robot')","work=Path(__file__).parent")
    save(arch+'.py',s)
(root/'capture_video.py').write_text((old/'capture_video.py').read_text())
s=(study/'rl_trials.py').read_text().replace("root=Path(__file__).parent.resolve()",f"root=Path('{study}')").replace("Path('/workspace/workspace/outputs/vla7/rl.json')","Path(__file__).parent/'records/rl.json'").replace("torch.FloatTensor","torch.FloatTensor")
save('rl.py',s)
