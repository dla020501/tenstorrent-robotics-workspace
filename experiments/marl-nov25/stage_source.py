import shutil,subprocess,sys,json
from pathlib import Path
src=Path('/workspace/workspace/outputs/vla-web')
target=Path('/data/s2/minseok/marl-nov25/atlas-staging/.sites-checkout')
base='8b810fccc930ae56b371af10bf12e898653ae39d'
paths=[Path(s) for s in subprocess.check_output(['git','diff','--diff-filter=AM','--name-only','-z',base,'HEAD'],cwd=src).decode().split('\0') if s]
groups=[[]];size=0
for p in sorted(paths):
 if p.suffix not in ['.mp4','.jpg','.zip']:continue
 n=(src/p).stat().st_size
 if size+n>47*1024**2:
  groups.append([]);size=0
 groups[-1].append(p);size+=n
groups.append([p for p in paths if p.suffix not in ['.mp4','.jpg','.zip']])
i=int(sys.argv[1])
if i<0:print([(n,len(g),round(sum((src/p).stat().st_size for p in g)/1024**2,1)) for n,g in enumerate(groups)])
else:
 for p in groups[i]:
  (target/p).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src/p,target/p)
 if i==len(groups)-1:
  deleted=subprocess.check_output(['git','diff','--diff-filter=D','--name-only','-z',base,'HEAD'],cwd=src).decode().split('\0')
  for p in filter(None,deleted):(target/p).unlink(missing_ok=True)
 print(i,len(groups[i]),'of',len(groups))
