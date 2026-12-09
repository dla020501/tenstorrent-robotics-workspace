"""Inventory the existing FP32 mass factor graph and validated fixture orientation."""
import ast,collections
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 root=DATA/'decplm';folder=root/'mujoco-adaptive/factor-m-inventory-v1';folder.mkdir(exist_ok=True);out=folder/'reference.json'
 if out.exists():raise FileExistsError(out)
 p=root/'mujoco-adaptive/batch16-dynamics-v2/native.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources={**proof['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 p=root/'parameterized-core/batch16-opt-v2/factor_m/codegen/graph_0/main.py';sources[str(p)]=digest(p);f=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_main');counts=dict(collections.Counter(ast.unparse(n.func) for n in ast.walk(f) if isinstance(n,ast.Call)))
 rows=[]
 for row in proof['records']:
  p=root/'mujoco-adaptive/batch16-dynamics-v2'/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
  with np.load(p) as z:m=z['qM'].copy();factor=z['qLD'].copy()
  assert np.isfinite(m).all() and np.isfinite(factor).all() and np.all(np.tril(factor,-1)==0)
  reference=np.linalg.cholesky(m.astype(np.float64)).transpose(0,2,1)
  rows.append(dict(file=row['file'],environments=len(m),symmetry_error=float(abs(m-m.transpose(0,2,1)).max()),upper_cholesky_max_difference=float(abs(factor-reference).max()),minimum_diagonal=float(np.diagonal(factor,axis1=1,axis2=2).min())))
 write_json(out,dict(passed=True,sources_sha256=sources,operation_counts=counts,records=rows,scope='Inventory only: qLD is upper triangular on validated fixtures. NumPy comparison is diagnostic, not parity proof for a replacement; original NPU sqrt/divide semantics and downstream original-C accuracy must be validated.',checked_at=now()))
 print('FACTOR_M_INVENTORY',rows)
if __name__=='__main__':main()
