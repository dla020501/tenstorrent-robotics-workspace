"""Make same-state side-by-side videos and keep hashes plus source metadata for both sides."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
r=root/'results';p=root/'public';cam=p/'movies';cam.mkdir(parents=True,exist_ok=True)
old=Path('/data/s2/minseok/fp32-nov29')
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def probe(f):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=width,height,r_frame_rate,nb_frames,duration','-of','json',str(f)]))['streams'][0]
pairs=[]
def render(name,a,b,note,initial,weights,results):
    aa,bb=probe(a),probe(b)
    assert aa['r_frame_rate']==bb['r_frame_rate'] and (aa['width'],aa['height'])==(bb['width'],bb['height'])
    t=max(float(x['duration']) for x in [aa,bb])
    filters=[]
    for idx,(label,meta) in enumerate([('Original PyTorch CPU',aa),('Skill port on NPU',bb)]):
        extra=t-float(meta['duration'])
        filters.append(f"[{idx}:v]scale=320:-2,pad=iw:ih+22:0:22:color=black,drawtext=text='{label}':fontcolor=white:fontsize=13:x=7:y=3,tpad=stop_mode=clone:stop_duration={extra:.4f}[v{idx}]")
    filters.append('[v0][v1]hstack=shortest=1[mix]')
    out=cam/(name+'.mp4')
    subprocess.run(['ffmpeg','-y','-loglevel','error','-nostdin','-threads','1','-i',str(a),'-threads','1','-i',str(b),'-filter_complex_threads','1','-filter_complex',';'.join(filters),'-map','[mix]','-threads','1','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
    pairs.append(dict(name=name,file=out.name,sha256=h(out),note=note,initial_observation_sha256=initial,same_weights_sha256=weights,results=results,
                      original_file=a.name,original_sha256=h(a),port_file=b.name,port_sha256=h(b),original_meta=aa,port_meta=bb))
fp=r/'flow-original-episodes.json'
if fp.exists():
    for q in json.loads(fp.read_text()):
        tt=next(x for x in q['compared_archival'] if x['evaluator']=='tt')
        render('flow-seed'+str(q['seed']),r/q['video'],old/'policies-c'/tt['archival_video'],'Adroit Hammer, actual frames sampled from the port and unmodified CPU at identical control intervals; 200 physics steps.',q['initial_observation_sha256'],q['trained_weights_sha256'],[q['success'],tt['success']])
ap=r/'act-original-rollouts.json'
if ap.exists():
    for q in json.loads(ap.read_text()):
        tt=next(t for t in q['archived_skill'] if t['eval']=='tt')
        cc=q['original_cpu'];render('act-'+q['weights'],r/cc['clip'],old/'tasks/videos'/tt['clip'],'ACT original CPU versus skill (20 corrected norms and 21 convolution gradients) full-model NPU inference. ALOHA Transfer seed 42, identical policy state dictionary.',cc['initial_observation_sha256'],q['checkpoint_sha256'],[cc['success'],tt['success']])
dp=[r/('pusht-roll-'+m+'.json') for m in ('original','port')]
if all(f.exists() for f in dp):
    a,b=[json.loads(f.read_text()) for f in dp]
    if a['success'] is not None and b['success'] is not None:
        assert a['shared_head_sha256']==b['shared_head_sha256'] and a['init_observation_sha256']==b['init_observation_sha256']
        render('diffusion-pusht-seed42',r/'pusht-roll-original.mp4',r/'pusht-roll-port.mp4','Diffusion Policy fixed common weights, original CPU at left, same policy with final Conv1d as FP32 NPU linear readout on right. Physical simulation on CPU.',a['init_observation_sha256'],a['shared_head_sha256'],[a['success'],b['success']])
(p/'paired-movies.json').write_text(json.dumps(pairs,indent=2))
print([(x['file'],x['results']) for x in pairs])
