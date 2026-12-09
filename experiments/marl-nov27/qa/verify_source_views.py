import base64
import gzip
from pathlib import Path
import re
import subprocess

root=Path('/workspace/workspace/outputs/vla-web')
files=sorted((root/'dist/files').glob('*.html'))
proc=subprocess.Popen(['git','cat-file','--batch'],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
count=0
for p in files:
    proc.stdin.write(('c21e6ab:'+str(p.relative_to(root))+'\n').encode())
    proc.stdin.flush()
    head=proc.stdout.readline().split()
    assert head[1]==b'blob',p
    old=proc.stdout.read(int(head[2]));assert proc.stdout.read(1)==b'\n'
    old_code=re.search(rb'<div class="codebox"><pre>(.*?)</pre></div>',old,re.S).group(1)
    tokens=[]
    for i,line in enumerate(old_code.split(b'\n'),1):
        match=re.fullmatch(rb'<span class="line" id="L(\d+)"><a [^>]+>\d+</a>(.*)</span>',line)
        assert match and int(match[1])==i,p
        tokens.append(match[2])
    new=re.search(rb'id="source-tokens">([a-zA-Z0-9/+=]+)</script>',p.read_bytes())
    assert new and gzip.decompress(base64.b64decode(new[1]))==b'\n'.join(tokens),p
    count+=len(tokens)
proc.stdin.close();assert proc.wait()==0
print(len(files),'source views;',count,'numbered lines with identical highlighted code to the uncompressed revision.')
