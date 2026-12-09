"""Identify imported code, shared objects and hash the supplemental run inputs on its own PyTorch version."""
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import torch
import ttnn
from bench import data,digest

root=Path(__file__).resolve().parent
bundles=[]
for d in md.distributions():
    if (d.metadata['Name'] or '').lower()=='ttnn':
        bundles.append({'version':d.version,'location':str(d.locate_file(''))})
libs=set()
for line in Path('/proc/self/maps').read_text().splitlines():
    filename=line.split()[-1]
    if any(tag in filename for tag in ('libtt_metal.so','/_ttnn')) and filename.startswith('/'):
        libs.add(filename)

def file_sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

rows={str(n):digest(data(n)) for n in (64,256,1024,2048)}
primary=json.loads((root/'measurements.json').read_text())
matched=all(rows[str(r['sequence'])]==r['cpu_bf16_input_hash'] for r in primary['rows'])
doc=dict(torch=torch.__version__,module=str(ttnn.__file__),first_metadata=md.version('ttnn'),visible_distributions=bundles,shared_objects={path:file_sha(path) for path in sorted(libs)},input_hash_by_length=rows,identical_inputs_to_primary=matched)
(root/'bundle-identity.json').write_text(json.dumps(doc,indent=2)+'\n')
print(doc['torch'],doc['first_metadata'],matched)
assert matched
