from pathlib import Path
from flax.traverse_util import flatten_dict
from openpi.models import model
import numpy as np,json,hashlib
root=Path(__file__).parent;out=root/'host-params';out.mkdir(exist_ok=True)
arrays=model.restore_params(root/'checkpoint/params',restore_type=np.ndarray);manifest=[]
for i,(key,value) in enumerate(flatten_dict(arrays).items()):
 p=f'{i:04d}.npy';np.save(out/p,value);manifest.append([list(key),p,str(value.dtype),hashlib.sha256(value.tobytes()).hexdigest()])
(out/'manifest.json').write_text(json.dumps(manifest))
