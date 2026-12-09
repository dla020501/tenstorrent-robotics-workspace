from pathlib import Path
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        parts=p.read_bytes().split(b'\0')
        if not parts or not parts[0].endswith(b'ffmpeg'):continue
        fname=parts[-2].decode()
        if '/fp32-nov29/vla-libero/clips/' not in fname:continue
        vals=dict(s.split(': ') for s in (p.parent/'io').read_text().splitlines())
        print(Path(fname).stem,2*(int(vals['rchar'])//(256*256*3)-1))
    except OSError:pass
