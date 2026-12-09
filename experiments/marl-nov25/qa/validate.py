import collections,csv,hashlib,json,subprocess,sys,zipfile,re
from pathlib import Path
from urllib.parse import urlsplit,unquote
from html.parser import HTMLParser
d=Path('/workspace/workspace/outputs/vla-web/dist')
anchors={};dest=[]; broken=[]
class Checker(HTMLParser):
    def handle_starttag(self,tag,attrs):
        n=dict(attrs)
        if n.get('id'):anchors[self.path].add(n['id'])
        if tag=='video':self.movies+=1
        for a in ('href','src','poster'):
            if n.get(a) is None:continue
            path=urlsplit(n[a])
            if path.scheme or path.netloc:continue
            dest.append(((self.path.parent/unquote(path.path)).resolve() if path.path else self.path,unquote(path.fragment),self.path))
gallery_count=0
for p in d.rglob('*.html'):
    c=Checker();c.path=p;c.movies=0;anchors[p]=set();c.feed(p.read_text())
    if p.name=='videos.html':gallery_count=c.movies
for p,frag,source in dest:
    if not p.is_file() or frag and frag not in anchors.get(p,set()):broken.append((source.name,p.name,frag))
assert not broken,broken[:20]
man=json.loads((d/'data/videos.json').read_text())
assert gallery_count==len(man)
for v in man:
    f=d/v['video']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==v['sha256'],f
    assert v['codes'] and v['results'],v['id']
    assert (d/v['poster']).stat().st_size>1000
for z in (d/'data').glob('*.zip'):
    with zipfile.ZipFile(z) as archive:
        assert archive.testzip() is None,z
        for fn in archive.namelist():
            if fn.endswith(('.py','.sh','.patch','.md','.json','.txt','.csv','.log')):
                b=archive.read(fn)
                assert not re.search(rb'(?:hf_[a-zA-Z0-9]{25,}|gh[pousr]_[a-zA-Z0-9]{30,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)',b),(z.name,fn)
print(len(anchors),'pages;',len(dest),'local links/assets/anchors resolved;',len(man),'verified MP4 SHA256;',dict(collections.Counter(v['group'] for v in man)))
