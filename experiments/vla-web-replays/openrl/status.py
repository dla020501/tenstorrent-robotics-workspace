from pathlib import Path
import os
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        parts=p.read_bytes().split(b'\0')
        if not parts or not parts[0].endswith(b'ffmpeg'):continue
        fname=parts[-2].decode()
        if '/openrl/media/' not in fname:continue
        vals=dict(x.split(': ') for x in (p.parent/'io').read_text().splitlines())
        print(Path(fname).stem, int(vals['rchar'])//(512*256*3))
    except OSError:pass
