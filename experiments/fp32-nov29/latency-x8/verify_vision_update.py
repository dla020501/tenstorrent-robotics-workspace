from pathlib import Path
import json,zipfile,hashlib,subprocess,sys
root=Path(__file__).resolve().parent
color=sys.argv[1]
target=root/color
files={'vision':{'pcie-torch_xla.jsonl':6,'pcie-ttnn082.jsonl':3},'update':{'pcie-act.jsonl':4}}[color]
summary={}
for name,n in files.items():
    events=[json.loads(x) for x in (target/name).read_text().splitlines()]
    assert len(events)==2+2*n and events[0]['stage']=='before_process' and events[-1]['stage']=='after_process'
    assert all(x['valid'] and x['cpu_affinity']==[48,49,50,51] and x['device']=='/dev/tenstorrent/29' for x in events)
    assert all(x['endpoint']['current_link_width']==x['upstream']['current_link_width']=='8' and x['upstream']['current_link_speed']==x['endpoint']['current_link_speed']=='32.0 GT/s PCIe' for x in events)
    gpu=[e for e in events if e['require_open']]
    assert gpu and all(set(e['device_fds'].values())=={'/dev/tenstorrent/29'} for e in gpu)
    assert all(e['endpoint']['bdf']=='0000:86:00.0' and e['upstream']['bdf']=='0000:80:01.6' for e in events)
    summary[name]={'events':len(events),'in_process_pre_post_gpu_checks':len(gpu),'worker_pid':sorted({e['pid'] for e in gpu}),'physical_fds':sorted({dev for e in gpu for dev in e['device_fds'].values()}),'from':events[0]['timestamp'],'to':events[-1]['timestamp']}
proof={'selected_chip':21,'endpoint':'0000:86:00.0','upstream_port':'0000:80:01.6','sysfs_rate':'32.0 GT/s PCIe','width':8,'aggregation':'Each process and each measured case checked before and after; per-device cases additionally inspected own process file descriptors. CPU paths do not require device access.','proof_files':summary}
(target/'hardware-proof.json').write_text(json.dumps(proof,indent=2))
subprocess.run([sys.executable,str(target/('summarize.py' if color=='vision' else 'package.py'))],check=True)
rawfiles=('torch_xla','ttnn082') if color=='vision' else ('results',)
for n in rawfiles:
    d=json.loads((target/(n+'.json')).read_text())
    assert d['selector']=='21' and d['fd']==['/dev/tenstorrent/29']
    assert all(len(v['latency_ns'])==d['n'] for v in d['cases'].values())
    if color=='vision':assert d['n']==200 and d['warmup']==25
    else:assert d['n']==60 and d['warmup']==10
key='results.json' if color=='vision' else 'summary.json'
file=target/key
d=json.loads(file.read_text());d['hardware_proof']=proof;file.write_text(json.dumps(d,indent=2))
bundle=target/('grid-latency-evidence.zip' if color=='vision' else 'act-update-latency-evidence.zip')
newfile=bundle.with_suffix('.tmp')
with zipfile.ZipFile(bundle) as source, zipfile.ZipFile(newfile,'w',compression=zipfile.ZIP_DEFLATED) as out:
    for name in source.namelist():out.writestr(name,file.read_bytes() if name==key else source.read(name))
    out.write(Path(__file__),'verify_vision_update.py')
newfile.replace(bundle)
with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
print(proof)
