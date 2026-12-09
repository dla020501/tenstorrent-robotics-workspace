from pathlib import Path
import hashlib,json,tarfile,os,time
R=Path(__file__).resolve().parents[2]
old=Path('/data/s2/minseok/vla-web-replays/libero')
archive=Path('/data/s2/minseok/vla-web-replays/blackhole-vla-site.tar.gz')
audit={}
def sha(data):return hashlib.sha256(data).hexdigest()
with tarfile.open(archive) as t:
    for tr,ev in [('cpu','cpu'),('tt','cpu'),('cpu','tt'),('tt','tt')]:
        stem=f'dream_retrained_{tr}_{ev}';file=old/'results'/(stem+'.json')
        member,=[m for m in t.getmembers() if m.name.startswith('dist/raw/capture-libero-results-'+stem+'.json-') and m.name.endswith('.json')]
        raw=t.extractfile(member).read()
        copy=R/'results'/file.name
        end=time.monotonic()+1800
        while True:
            current=file.read_bytes()
            if copy.exists() and copy.read_bytes()!=raw:break
            if current!=raw:
                val=json.loads(current)
                assert val['train']==tr and val['eval']==ev and len(val['initial_observation_sha256'])==64
                copy.write_bytes(current)
                break
            if time.monotonic()>end:raise TimeoutError(stem)
            time.sleep(2)
        if file.read_bytes()!=raw:
            file.write_bytes(raw)
            backup=R/'logs'/'replay_recovery'/file.name
            if backup.exists():
                assert backup.read_bytes()==raw
                ts=backup.stat().st_mtime_ns
            else:ts=(old/'logs'/f'dream-{tr}-{ev}.log').stat().st_mtime_ns
            os.utime(file,ns=(ts,ts))
        assert file.read_bytes()==raw
        audit[stem]=dict(restored_file_sha256=sha(file.read_bytes()),archived_sha256=sha(raw),checked_archive_member=member.name,fresh_result_sha256=sha(copy.read_bytes()))
        (R/'logs/replay_recovery/audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        print(stem,'verified',flush=True)
