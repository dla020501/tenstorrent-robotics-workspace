"""Read the actual LIBERO agent-view camera without changing the policy camera gate."""
from pathlib import Path
import fcntl, json, os, subprocess, hashlib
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
        self.actions=hashlib.sha256()
        self.trace=[]
        self.proc=subprocess.Popen(['/usr/bin/ffmpeg','-hide_banner','-loglevel','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','256x256','-r','10','-i','pipe:0','-an','-c:v','libx264','-threads','1','-preset','fast','-pix_fmt','yuv420p','-crf','24','-movflags','+faststart',str(self.path)],stdin=subprocess.PIPE)
    def action(self,act):
        values=np.asarray(act,dtype='<f4')
        self.trace.append(values.copy())
        self.actions.update(values.tobytes())
    def frame(self, env):
        rgb=env.sim.render(camera_name='agentview',width=256,height=256)
        self.proc.stdin.write(np.ascontiguousarray(rgb[::-1]).tobytes())
        self.frames+=1
    def finish(self,success,steps):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError(f'ffmpeg failed for {self.path}')
        trace_path=self.path.with_suffix('.actions.npy')
        np.save(trace_path,np.stack(self.trace))
        row=dict(action_trace=str(trace_path),success=success,steps=steps,frames=self.frames,video=str(self.path),sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),actions_sha256=self.actions.hexdigest())
        self.path.with_suffix('.json').write_text(json.dumps(row))
        Path(os.environ['FP32_RUN'],'last_capture.json').write_text(json.dumps(row))
