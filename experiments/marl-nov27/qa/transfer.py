from pathlib import Path
import hashlib
import shutil
from zipfile import ZipFile,ZIP_STORED

study=Path('/data/s2/minseok/marl-nov27')
dest=Path('/workspace/workspace/outputs/vla-web/dist/data')
limit=24*1024**2
for name,base in [('mapush-resident-source.zip','mid'),('mapush-resident-data.zip','mid'),('upper27_code.zip','upper'),('upper27_data.zip','upper'),('mapush-fixed-adam.zip','adam_control')]:
    src=study/base/name
    assert src.stat().st_size<=limit
    with ZipFile(src) as z:assert z.testzip() is None
    shutil.copyfile(src,dest/name)
    assert hashlib.file_digest(src.open('rb'),'sha256').digest()==hashlib.file_digest((dest/name).open('rb'),'sha256').digest()
src=study/'mid/mapush-resident-trajectories.zip'
names=[]
with ZipFile(src) as z:
    assert z.testzip() is None
    if src.stat().st_size<=limit:
        names=[src.name]
        shutil.copyfile(src,dest/src.name)
    else:
        size=0
        files=[]
        for entry in z.infolist():
            if entry.is_dir():
                continue
            if size+entry.file_size>18*1024**2:
                name=f'mapush-resident-trajectories-{len(names)+1}.zip'
                with ZipFile(dest/name,'w',ZIP_STORED) as group:
                    for item in files:group.writestr(item,z.read(item))
                names.append(name)
                files=[]
                size=0
            files.append(entry.filename)
            size+=entry.file_size
        if files:
            name=f'mapush-resident-trajectories-{len(names)+1}.zip'
            with ZipFile(dest/name,'w',ZIP_STORED) as group:
                for item in files:group.writestr(item,z.read(item))
            names.append(name)
for n in names:
    with ZipFile(dest/n) as z:assert z.testzip() is None
a=study/'qa/asset-links.md'
s=a.read_text().split('\n\n중간 정책의 실제 관절')[0]
a.write_text(s+'\n\n중간 정책의 실제 관절·상자 궤적도 내려받을 수 있다. '+' · '.join('[PhysX 궤적 '+str(i+1)+'](../data/'+n+')' for i,n in enumerate(names)))
