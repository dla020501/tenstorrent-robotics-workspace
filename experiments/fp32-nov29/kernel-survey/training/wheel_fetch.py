from pathlib import Path
import hashlib,json,requests,zipfile
d=Path(__file__).parent/'new_wheel';d.mkdir(exist_ok=True)
p=requests.get('https://pypi.org/pypi/ttnn/0.82.0/json',timeout=20).json()
f=next(x for x in p['urls'] if x['filename'].endswith('cp312-cp312-manylinux_2_34_x86_64.whl'))
w=d/f['filename']
if not w.is_file():
 with requests.get(f['url'],stream=True,timeout=45) as response,w.open('wb') as out:
  response.raise_for_status()
  for chunk in response.iter_content(1048576):out.write(chunk)
with w.open('rb') as inf:assert hashlib.file_digest(inf,'sha256').hexdigest()==f['digests']['sha256']
with zipfile.ZipFile(w) as z:z.extractall(d/'site')
# Python zipfile.extractall omits executable bits. Restore the wheel-recorded permissions.
with zipfile.ZipFile(w) as z:
 for i in z.infolist():
  mode=(i.external_attr>>16)&0o777
  if mode:(d/'site'/i.filename).chmod(mode)
(Path(__file__).parent/'wheel-download.json').write_text(json.dumps(dict(version=p['info']['version'],url=f['url'],sha256=f['digests']['sha256'],requires_dist=p['info']['requires_dist']),indent=2))
