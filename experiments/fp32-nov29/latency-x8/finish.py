"""Collect the fully verified latency run, receipts and public replay code without duplicating the existing trained weights."""
from pathlib import Path
import csv,json,hashlib,shutil
from zipfile import ZipFile,ZIP_DEFLATED
D=Path(__file__).resolve().parent
R=Path('/workspace/workspace/outputs/vla-web')
E=R/'dist/brief/evidence'
A=R/'dist/kernel-downloads/latency-x8-replay.zip'
cpu=json.loads((D/'attention/cpu-current.json').read_text())
with (E/'x8-attention-cpu.csv').open('w',encoding='utf-8-sig',newline='') as h:
    w=csv.writer(h);w.writerow(['sequence','threads','n','p50_ms','p95_ms','dtype'])
    for r in cpu['rows']:w.writerow([r['sequence'],r['threads'],r['samples'],r['p50_ms'],r['p95_ms'],'BF16'])
summary=json.loads((D/'rollout/summary.json').read_text());assert len(summary['rows'])==4
for r in summary['rows']:
    assert r['steps']==300 and r['calls']==3 and not r['success']
for vid in sorted((D/'rollout/videos').glob('act-full-*.mp4')):
    dest=R/'dist/brief/media'/vid.name
    if dest.exists():assert dest.read_bytes()==vid.read_bytes()
    else:shutil.copyfile(vid,dest)
shutil.copyfile(D/'rollout/summary.json',E/'x8-act-rollout.json')
shutil.copyfile(D/'native/linkcheck.py',E/'x8-linkcheck.py')
proof=json.loads((E/'x8-links.json').read_text())
arr=[json.loads(line) for line in (D/'rollout/pcie-rollout.jsonl').read_text().splitlines()]
for rec in arr:
    assert rec['valid']
    for k in ('endpoint','upstream'): assert rec[k]['current_link_width']=='8' and rec[k]['current_link_speed']=='32.0 GT/s PCIe'
    if rec['require_open']: assert set(rec['device_fds'].values())=={'/dev/tenstorrent/29'}
active=[r for r in arr if r['require_open']];assert len(active)==4
proof['groups']=[g for g in proof['groups'] if g['group']!='ACT full closed-loop rollout']
proof['groups'].append({'group':'ACT full closed-loop rollout','confirmed':len(active),'before':active[0],'after':active[-1]})
(E/'x8-links.json').write_text(json.dumps(proof,indent=2))
def merge(z,base,group,skip=()):
    with ZipFile(base) as other:
        assert other.testzip() is None
        for i in other.infolist():
            if i.filename.endswith(skip):continue
            z.writestr(group+'/'+i.filename,other.read(i))
with ZipFile(A,'w',ZIP_DEFLATED,compresslevel=9) as z:
    merge(z,D/'attention/attention-x8.zip','attention')
    merge(z,D/'attention/attention-x8-cpu-scaling.zip','attention-cpu')
    merge(z,D/'vision/grid-latency-evidence.zip','vision')
    merge(z,D/'policy/policy-latency-compact.zip','policy')
    merge(z,D/'update/act-update-latency-evidence.zip','update',('.pt',))
    merge(z,D/'rollout/act-rollout-x8-evidence.zip','rollout',('.mp4',))
    for file in sorted((D/'native').iterdir()):
        if file.is_file() and file.suffix in ('.json','.py','.log','.sh'):z.write(file,'native/'+file.name)
    for f in ['latency-x8.csv','x8-cpu-scaling.csv','x8-attention-cpu.csv','x8-transfer.csv','x8-links.json','x8-act-rollout.json']:
        z.write(E/f,'tables/'+f)
    z.write(D/'export.py','tools/export.py');z.write(D/'proof.py','tools/proof.py')
    z.writestr('README.txt','2026-11-29, Blackhole, PCIe 5.0 x8 remeasurement. Per-directory scripts, raw samples, CPU controls, and process-local device FD and negotiated PCIe status. Public page: https://blackhole-vla-research-atlas.dla6415.chatgpt.site/research-verdict#latency . Existing source data and weights are reused, including ACT output-layer fixture (kernel-downloads/latency-act-replay.zip), MAPush policy inputs (kernel-downloads/latency-mapush-replay.zip), and OpenVLA hidden states (kernel-downloads/latency-inputs.zip and the original public OpenVLA Spatial HF head). These downloads are on the same public site. Four ACT episode MP4s are separately linked on the website. Host thread-scaling and previously published comparisons are distinct. Times in tables are synchronized warm single-request milliseconds, not pure kernel duration.\n')
with ZipFile(A) as z:assert len(set(z.namelist()))==len(z.namelist()) and z.testzip() is None
print('archive',A.stat().st_size,'bytes')
