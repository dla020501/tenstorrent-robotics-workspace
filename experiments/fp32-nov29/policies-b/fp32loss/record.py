"""Read the actual LIBERO agent-view camera without changing the policy camera gate."""
from pathlib import Path
import fcntl, json, os, subprocess
import numpy as np

class EpisodeRecorder:
    def __init__(self):
        root=Path(__file__).resolve().parent/'clips'
        slug=os.environ['REPLAY_SERIES']
        with (root/(slug+'.count')).open('a+') as counter:
            fcntl.flock(counter,fcntl.LOCK_EX)
            counter.seek(0)
            index=int(counter.read().strip() or 0)
            counter.seek(0);counter.truncate();counter.write(str(index+1));counter.flush()
        self.path=root/f'{slug}-{index}.mp4'
        self.frames=0
        self.proc=subprocess.Popen(['/usr/bin/ffmpeg','-hide_banner','-loglevel','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','256x256','-r','10','-i','pipe:0','-an','-c:v','libx264','-threads','1','-preset','fast','-pix_fmt','yuv420p','-crf','24','-movflags','+faststart',str(self.path)],stdin=subprocess.PIPE)
    def frame(self, env):
        rgb=env.sim.render(camera_name='agentview',width=256,height=256)
        self.proc.stdin.write(np.ascontiguousarray(rgb[::-1]).tobytes())
        self.frames+=1
    def finish(self,success,steps):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError(f'ffmpeg failed for {self.path}')
        self.path.with_suffix('.json').write_text(json.dumps(dict(success=success,steps=steps,frames=self.frames)))
