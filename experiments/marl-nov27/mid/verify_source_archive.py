"""Smoke-test published code independently of the machine's local decPLM Python import path."""
import json,os,subprocess,tempfile,zipfile,shutil
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
def verify():
    with tempfile.TemporaryDirectory(dir=root/'tmp') as folder:
        dest=Path(folder)
        with zipfile.ZipFile(root/'mapush-resident-source.zip') as z:z.extractall(dest)
        shutil.copy2(root/'data/native-batch-cpu.pt',dest/'data/native-batch-cpu.pt')
        env=os.environ.copy();env['PYTHONPATH']='';env['OMP_NUM_THREADS']='1';env['OPENBLAS_NUM_THREADS']='1'
        env['MAPUSH_ROOT']=str(Path(os.environ.get('MAPUSH_ROOT','/workspace/workspace/MAPush')).resolve())
        cp=subprocess.run([os.environ.get('MAPUSH_FORGE_PYTHON','/opt/venvs/forge/bin/python'),'-u','resident_ppo.py','cpu'],cwd=dest,env=env,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=90,check=True)
        a=torch.load(dest/'data/cpu-trained.pt',weights_only=True)
        b=torch.load(root/'data/cpu-trained.pt',weights_only=True)
        assert a.keys()==b.keys()
        maxerr=max((a[k]-b[k]).abs().max().item() for k in a)
        assert maxerr==0.
        (root/'source-smoke.json').write_text(json.dumps(dict(execution='clean ZIP extraction, PYTHONPATH empty, installed CPU torch + source archive + native-batch-cpu dataset + public MAPush upstream',
             command='python resident_ppo.py cpu',epochs=10,matched_tensors=len(a),maximum_parameter_error=maxerr),indent=2))
if __name__=='__main__':verify()
