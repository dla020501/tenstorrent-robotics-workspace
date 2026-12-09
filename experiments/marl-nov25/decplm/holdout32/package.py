"""Write a portable measurement archive and check all four synchronized movie grids."""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import numpy as np

ROOT=Path(__file__).resolve().parent
ARMS=['cpu--cpu','cpu--tt-xla','tt-xla--cpu','tt-xla--tt-xla']
NAMES=['box_xy','box_bottom_height','box_quaternion_wxyz','box_linear_velocity_world','box_angular_velocity_world','command']
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def clip(arm):
    path=ROOT/(arm+'.mp4')
    stat=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,height,width,nb_frames,r_frame_rate','-of','json',str(path)]))['streams'][0]
    subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(path),'-f','null','-'],check=True)
    assert stat['nb_frames']=='140' and stat['r_frame_rate']=='10/1' and stat['codec_name']=='h264'
    return dict(training=arm.split('--')[0],inference=arm.split('--')[1],path=path.name,sha256=sha(path),bytes=path.stat().st_size,**stat,full_decode_ok=True,
        seeds=list(range(61000,61032)),source='PhysX measured qpos sampled every five control steps; MuJoCo forward kinematics projected to XY. Graph uses all eight collision-box corners, sampled height from original 50 Hz trajectory.')
def main():
    with ThreadPoolExecutor(max_workers=4) as p:clips=list(p.map(clip,ARMS))
    (ROOT/'videos.json').write_text(json.dumps(clips,indent=2))
    evidence=ROOT/'holdout32-measurements.zip'
    with ZipFile(evidence,'w',ZIP_DEFLATED,compresslevel=5) as bundle:
        bundle.write(ROOT/'summary.json','summary.json')
        bundle.write(ROOT/'episodes.csv','episodes.csv')
        bundle.write(ROOT/'videos.json','videos.json')
        for arm in ARMS:
            source=ROOT/'rollouts'/arm
            bundle.write(source/'batch.json',f'{arm}/batch.json')
            for seed in range(61000,61032):
                directory=source/str(seed); name=f'{arm}/{seed}'
                result=json.loads((directory/'result.json').read_text())
                rows=json.loads((directory/'measurements.json').read_text())
                arrays={n:np.asarray([r[n] for r in rows],dtype='<f8') for n in NAMES+['time']}
                for k in ['fall','self_collision']:arrays[k]=np.asarray([r['failure_flags'][k] for r in rows],dtype=np.bool_)
                with np.load(directory/'policy_io.npz') as io_data:arrays['initial_actor_observation']=io_data['actor_inputs'][0]
                with np.load(directory/'state.npz') as s:arrays['recorded_qpos_10hz']=s['qpos']
                arrays['qpos_times_s']=np.asarray([r['time'] for r in rows[::5]],dtype='<f8')
                if hashlib.sha256(arrays['initial_actor_observation'].astype('<f4').tobytes()).hexdigest()!=result['initial_actor_observation_sha256']:raise ValueError('initial observations SHA mismatch')
                packed=io.BytesIO();np.savez_compressed(packed,**arrays)
                bundle.writestr(name+'/measured.npz',packed.getvalue(),compress_type=ZIP_STORED)
                bundle.write(directory/'result.json',name+'/result.json')
                bundle.write(directory/'randomization.json',name+'/randomization.json')
                hashes={n:sha(directory/n) for n in ['measurements.json','policy_io.npz','state.npz','result.json','randomization.json']}
                bundle.writestr(name+'/original-sha256.json',json.dumps(hashes))
    with ZipFile(evidence) as f:assert f.testzip() is None
    src=ROOT/'holdout32-code.zip'
    with ZipFile(src,'w',ZIP_DEFLATED) as f:
        for n in ['batch.py','run_batch.sh','summarize.py','montage.py','package.py','REPLAY.txt']:
            f.write(ROOT/n,'nov25/holdout32/'+n)
        f.write(ROOT.parent/'score.py','nov25/score.py')
    index=dict(summary='summary.json',videos='videos.json',code={'path':src.name,'sha256':sha(src)},data={'path':evidence.name,'sha256':sha(evidence),'bytes':evidence.stat().st_size})
    (ROOT/'artifacts.json').write_text(json.dumps(index,indent=2))
if __name__=='__main__':
    main()
