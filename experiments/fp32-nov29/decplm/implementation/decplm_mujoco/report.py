import json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from .paths import OUTPUTS


def json_default(value):
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,Path): return str(value)
    raise TypeError(type(value).__name__)


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=json_default,allow_nan=False))
    temporary.replace(path)


class Reporter:
    def __init__(self,directory,kind,backend):
        self.directory=Path(directory).resolve();self.directory.mkdir(parents=True,exist_ok=True)
        self.kind,self.backend=kind,backend

    def progress(self,phase,current=0,total=None,**extra):
        atomic_json(self.directory/'status.json',{'status':'running','kind':self.kind,'backend':self.backend,'phase':phase,'current':current,'total':total,'updated_at':datetime.now(timezone.utc).isoformat(),**extra})

    def metric(self,metric):
        line=json.dumps(metric,ensure_ascii=False,default=json_default,allow_nan=False)
        with (self.directory/'metrics.jsonl').open('a') as stream: stream.write(line+'\n')
        print(line,flush=True)

    def finish(self,result,status='completed'):
        result={'kind':self.kind,'backend':self.backend,'completed_at':datetime.now(timezone.utc).isoformat(),**result}
        try: result['artifact_prefix']='/artifacts/'+str(self.directory.relative_to(OUTPUTS))
        except ValueError: pass
        atomic_json(self.directory/'result.json',result)
        atomic_json(self.directory/'status.json',{'status':status,'kind':self.kind,'backend':self.backend,'phase':status,'updated_at':datetime.now(timezone.utc).isoformat()})
        print(json.dumps(result,ensure_ascii=False,default=json_default,allow_nan=False),flush=True)
        return result
