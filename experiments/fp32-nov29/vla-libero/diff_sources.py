from pathlib import Path
from difflib import unified_diff
base=Path('/data/s2/minseok/vla7/src')
dst=Path(__file__).parent/'src'
lines=[]
for name in ('openvla-oft','VLA-Adapter','MergeVLA'):
    for p in sorted((dst/name).rglob('*.py')):
        rel=p.relative_to(dst)
        before=(base/rel).read_text().splitlines(keepends=True)
        after=p.read_text().splitlines(keepends=True)
        lines.extend(unified_diff(before,after,fromfile='a/'+str(rel),tofile='b/'+str(rel)))
(Path(__file__).parent/'author-fp32.patch').write_text(''.join(lines))
