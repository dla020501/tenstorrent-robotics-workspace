from pathlib import Path
import subprocess
import numpy as np

class Recorder:
    def __init__(self, path, fps):
        self.path=Path(path)
        self.fps=fps
        self.video=None
    def write(self, im):
        im=np.ascontiguousarray(im,dtype='uint8')
        if self.video is None:
            h,w=im.shape[:2]
            self.video=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(self.fps),'-i','-','-an','-vf','scale=trunc(min(480\\,iw)/2)*2:-2','-pix_fmt','yuv420p','-c:v','libx264','-preset','veryfast','-crf','24','-threads','1','-movflags','+faststart',str(self.path)],stdin=subprocess.PIPE)
        self.video.stdin.write(im.tobytes())
    def close(self):
        self.video.stdin.close()
        if self.video.wait()!=0:raise RuntimeError('video encoding failed')
