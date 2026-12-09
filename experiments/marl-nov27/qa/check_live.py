import hashlib
import json
from pathlib import Path
import subprocess
import re
import sys
from concurrent.futures import ThreadPoolExecutor

root=Path('/workspace/workspace/outputs/vla-web/dist')
host='https://blackhole-vla-research-atlas.dla6415.chatgpt.site/'
key=sys.stdin.readline().strip()
assert key and '\n' not in key
headers='header = "OAI-Sites-Authorization: Bearer '+key+'"\n'
files=['index.html','models/mapush.html','report.html','data/atlas-results.csv',
       'data/videos.json','data/mapush-mid-code.zip']
if len(sys.argv)>2:files.extend(sys.argv[2:])
else:files.extend(['media/marl-native-upper-eval_cpu_released_1.mp4','media/marl-native-upper-eval_tt_released_1.mp4'])
def verify(path):
    assert not path.startswith(('/', 'http')) and '..' not in path
    route=('/' if path=='index.html' else '/'+path.removesuffix('.html')) if path.endswith('.html') else '/'+path
    r=subprocess.run(['curl','-sS','--max-time','40','--config','-','--write-out','\n%{http_code}',host.rstrip('/')+route],
                     input=headers.encode(),capture_output=True)
    data,code=r.stdout.rsplit(b'\n',1)
    local=(root/path).read_bytes()
    result=dict(path=path,route=route,status=int(code),bytes=len(data),equal_to_checkout=data==local)
    if path.endswith('.html'):
        a=re.search(rb'<main\b[^>]*>.*?</main>',data,re.S)
        b=re.search(rb'<main\b[^>]*>.*?</main>',local,re.S)
        result['main_equal']=bool(a and b and a.group()==b.group())
    return result
with ThreadPoolExecutor(max_workers=4) as workers: result=list(workers.map(verify,files))
Path(sys.argv[1]).write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
