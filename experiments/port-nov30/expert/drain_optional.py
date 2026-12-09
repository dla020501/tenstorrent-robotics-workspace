"""Protect the physical worker if the bounded optional two-step rollout queue approaches its deadline."""
import os,signal,time,json
from pathlib import Path
root=Path(__file__).resolve().parent
host=Path('/proc/1819571'); sim=Path('/proc/1826801')
if not host.exists():raise SystemExit
assert b'residual_gain.py\x00octo\x00roll\x000\x001\x002' in (host/'cmdline').read_bytes()
while host.exists():
 start=int((host/'stat').read_text().split()[21])/os.sysconf('SC_CLK_TCK')
 age=float(Path('/proc/uptime').read_text().split()[0])-start
 if age<1150:time.sleep(min(8,1150-age));continue
 if not sim.exists():break
 assert b'/expert/sim.py' in (sim/'cmdline').read_bytes()
 report=root/'results/octo-gain-roll.json'
 rows=json.loads(report.read_text())['rollouts']
 if len(rows)<6:
  os.kill(int(sim.name),signal.SIGTERM)
  (root/'logs/drain-optional.json').write_text(json.dumps(dict(completed=len(rows),age=age,reason='Stop only this rollout CPU simulator before its 1200-second safety deadline; active policy operations can finish and TT worker can close normally. Primary extended training/rollout continues.',rows=rows)))
 break
