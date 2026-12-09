"""Pack original numerical fixtures for offline layer replay without full checkpoint downloads."""
from pathlib import Path
import json,hashlib,zipfile
D=Path(__file__).resolve().parent
files=[*sorted((D/'fixtures').iterdir()),D/'work/octo-jax-reference.npz',D/'work/octo-full-ref.npz',D/'work/groot-real-actions.npy',D/'work/human-full-ref.pt']
with zipfile.ZipFile(D/'fixtures.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    hashes={}
    for p in files:
        if p.is_file():
            k=str(p.relative_to(D));z.write(p,k);hashes[k]=hashlib.sha256(p.read_bytes()).hexdigest()
    z.writestr('fixture-sha256.json',json.dumps(hashes,indent=2))
with zipfile.ZipFile(D/'fixtures.zip') as z:assert z.testzip() is None
print((D/'fixtures.zip').stat().st_size)
