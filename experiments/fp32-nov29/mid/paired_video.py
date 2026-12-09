"""Render real first-episode author Isaac poses at 10 Hz, then align each counterpart by native step."""
from pathlib import Path
import json,subprocess,hashlib
from recamera import encode,ROOT

def main():
    selected=[('cpu','strict-cpu'),('xla','cpu')]
    vids=[]
    for eval_dev,tag in selected:
        path=ROOT/'author_runs'/f'author-{tag}-trained-{eval_dev}-seed0.json'
        row=json.loads(path.read_text())['rows'][2]
        meta=dict(suite='300',condition=f'FP32 CPU train / {eval_dev} eval',trained_on='cpu',evaluated_on=eval_dev,
                  seed=0,env_index=2,success=row['success'],steps=row['steps'],initial_sha256=row['initial_sha256'])
        vids.append(encode(ROOT/row['trajectory'],meta))
    assert vids[0]['initial_sha256']==vids[1]['initial_sha256']
    length=max(v['frames'] for v in vids)
    paths=[str(ROOT/v['path']) for v in vids]
    dst=ROOT/'media/paired-cpu-checkpoint-author300-env2.mp4'
    labels=['CPU eval','Blackhole vector FP32 eval']
    parts=[]
    for idx,v in enumerate(vids):
        text=f"{labels[idx]} | {'goal' if v['success'] else 'failure'} at step {v['steps']}"
        parts.append(f"[{idx}:v]tpad=stop_mode=clone:stop_duration=60,trim=end_frame={length},drawbox=x=0:y=302:w=iw:h=24:color=black@0.68:t=fill,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='{text}':x=13:y=306:fontsize=15:fontcolor=white[v{idx}]")
    graph=';'.join(parts+['[v0][v1]vstack=inputs=2[v]'])
    subprocess.run(['ffmpeg','-v','error','-y','-i',paths[0],'-i',paths[1],'-filter_complex',graph,'-map','[v]','-c:v','libx264','-threads','1','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],check=True)
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,codec_name','-of','json',str(dst)]))['streams'][0]
    assert int(meta['nb_read_frames'])==length
    summary=dict(path=str(dst.relative_to(ROOT)),source=vids,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),frames=length,fps=10,stream=meta,
        note='Two counterfactual first episodes of the same starting hash. Native Isaac poses and joint states, offscreen Go1 mesh rendering; shorter clip holds its terminal frame. Env 2 was selected from the four continuously recorded environments because a previous run had discordant outcomes.')
    (ROOT/'media/index.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
