from pathlib import Path
from datetime import datetime,timezone
import os,re,json,sys
from hashlib import sha256
def inspect(stage,mode,require_open=False):
    path=Path(__file__).resolve().parent/('pcie-'+mode+'.jsonl')
    event={'timestamp':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'stage':stage,'mode':mode,'require_open':require_open,'selector':os.getenv('TT_VISIBLE_DEVICES'),'metal_selector':os.getenv('TT_METAL_VISIBLE_DEVICES'),'cpu_affinity':sorted(os.sched_getaffinity(0))}
    try:
        node=Path('/dev/tenstorrent/29')
        st=node.stat()
        devptr=Path('/sys/dev/char')/f'{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}'/'device'
        endpoint=devptr.resolve(strict=True)
        assert endpoint==Path('/sys/bus/pci/devices/0000:86:00.0').resolve(strict=True),endpoint
        def read(p):
            return {'bdf':p.name,**{n:(p/n).read_text().strip() for n in ('current_link_width','current_link_speed','max_link_width','max_link_speed','vendor','device')}}
        event.update(device=str(node),major=os.major(st.st_rdev),minor=os.minor(st.st_rdev),upstream=read(endpoint.parent),endpoint=read(endpoint))
        opened={}
        for f in Path('/proc/self/fd').iterdir():
            try:
                target=os.readlink(f)
                if target.startswith('/dev/tenstorrent/'): opened[f.name]=target
            except FileNotFoundError:continue
        event['device_fds']=opened
        assert event['selector']==event['metal_selector']=='21'
        assert event['cpu_affinity']==[48,49,50,51]
        assert event['upstream']['bdf']=='0000:80:01.6' and event['endpoint']['vendor']=='0x1e52'
        assert all(x['current_link_width']=='8' and re.fullmatch(r'32(?:\.0+)? GT/s(?: PCIe)?',x['current_link_speed']) for x in (event['upstream'],event['endpoint']))
        if require_open: assert set(opened.values())=={str(node)},opened
        event['valid']=True
    except Exception as exc:
        event['valid']=False;event['error']=repr(exc)
        with path.open('a') as stream:stream.write(json.dumps(event)+'\n')
        raise
    with path.open('a') as stream:stream.write(json.dumps(event)+'\n')
    return event
if __name__=='__main__':inspect(sys.argv[1],sys.argv[2],False)
