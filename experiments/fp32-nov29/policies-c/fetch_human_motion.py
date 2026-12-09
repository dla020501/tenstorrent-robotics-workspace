"""Fetch the two public HITR reference motion files and pinned manifest from the authors' Drive."""
import hashlib,requests
from pathlib import Path
p=Path(__file__).parent/'human-motion';p.mkdir(exist_ok=True)
files={'OMOMO_sub1_largetable_011.pkl':'1E_xLBoXkm3jABRcU19FW5HTkqk91cJTK','OMOMO_sub1_largetable_013.pkl':'1rMQtV2qYkptM5zst9_BUx7UdxQ9ZEukp','motion.yaml':'1aFVvB42bHL0Kw33Scx-zR-eSN0ZYXlsu'}
EXPECTED={'motion.yaml': '1382c7b890302e01afd2c037c6d45ddbb8f0b43465c4a430a0c8b4b87b2be7cc', 'OMOMO_sub1_largetable_013.pkl': 'a5226f54bc5ce6c2d019b025f7d3619447da9f61b8464a7a680855dda22719cc', 'OMOMO_sub1_largetable_011.pkl': 'e2fbbd70944b24302414456cb16923e71bc7293243c8d18832549d73fe96fb6f'}
for name,file_id in files.items():
    res=requests.get('https://drive.usercontent.google.com/download',params=dict(id=file_id,export='download',confirm='t'),timeout=30);res.raise_for_status()
    if 'text/html' in res.headers.get('content-type',''):raise RuntimeError('Google Drive returned HTML')
    expected=EXPECTED[name]
    if hashlib.sha256(res.content).hexdigest()!=expected:raise RuntimeError(name+' content changed')
    (p/name).write_bytes(res.content)
