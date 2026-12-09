import os,time,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
root=Path('/data/s2/minseok/rdt-paper-cpu')
marker=root/'results/PlugCharger-v1/results.json'
while not marker.exists():time.sleep(5)
time.sleep(2)
print(json.dumps({'stage':'default PlugCharger attempt reached; starting supported sparse reward variant','utc':datetime.now(timezone.utc).isoformat()}),flush=True)
env=dict(os.environ);env['LD_LIBRARY_PATH']=str(root/'mesa/usr/lib/x86_64-linux-gnu')
with (root/'plug_sparse_compat.log').open('w') as log:
 subprocess.run([str(root/'venv/bin/python'),'-m','eval_sim.eval_rdt_maniskill_cpu_plug_compat'],cwd=root/'RoboticsDiffusionTransformer',env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
print('PlugCharger compatibility pass completed',flush=True)
