"""Make local replay copies, changing file outputs and camera recording only."""
from pathlib import Path
import shutil
orig=Path('/data/s2/minseok/vla7')
work=Path(__file__).resolve().parent
for name in ['src','downloads','build','tokens','demos','generated']:
    (work/name).symlink_to(orig/name, target_is_directory=True)
(work/'dreamrun/checkpoints').symlink_to(orig/'dreamrun/checkpoints',target_is_directory=True)
for name in ['sim_eval.py','sim_eval_dream.py','sim_eval_pi0.py','residual_policy.py','pi0_torch.py','adapter_torch.py','oft_torch.py','merge_tall.py','dream_retrained.py','pi0_native_roll.py']:
    src=(orig/name).read_text().replace('/workspace/workspace/outputs/vla7',str(work/'results'))
    (work/name).write_text(src)
for name in ['sim.py','sim_dream.py','sim_pi0.py']:
    src=(orig/name).read_text().replace('import pathlib,sys','from record import EpisodeRecorder\nimport pathlib,sys')
    src=src.replace('    done=False','    recorder=EpisodeRecorder()\n    recorder.frame(env)\n    done=False')
    src=src.replace('            steps+=1','            steps+=1\n            if steps%2==0 or done:\n                recorder.frame(env)')
    src=src.replace("    conn.send(('done',bool(done),steps))","    recorder.finish(bool(done),steps)\n    conn.send(('done',bool(done),steps))")
    (work/name).write_text(src)
