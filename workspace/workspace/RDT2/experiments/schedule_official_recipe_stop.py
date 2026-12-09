"""Run the training stop command at a specified UTC instant."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    schedule_path = Path(sys.argv[1])
    schedule = json.loads(schedule_path.read_text())
    target = datetime.fromisoformat(schedule['stop_at_utc'])
    assert target.tzinfo is not None
    schedule.update(pid=os.getpid(),state='armed',armed_at_utc=datetime.now(timezone.utc).isoformat())
    temporary = schedule_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(schedule,indent=2)+'\n')
    temporary.replace(schedule_path)
    print('ARMED',schedule['stop_at_utc'],flush=True)
    while (seconds := (target-datetime.now(timezone.utc)).total_seconds()) > 0:
        time.sleep(min(seconds,30))
    schedule.update(state='stopping',fired_at_utc=datetime.now(timezone.utc).isoformat())
    temporary.write_text(json.dumps(schedule,indent=2)+'\n')
    temporary.replace(schedule_path)
    result = subprocess.run([sys.executable,'-u','-m','experiments.stop_official_recipe_training'])
    schedule.update(state='stopped' if result.returncode == 0 else 'failed',stop_returncode=result.returncode,
        finished_at_utc=datetime.now(timezone.utc).isoformat())
    temporary.write_text(json.dumps(schedule,indent=2)+'\n')
    temporary.replace(schedule_path)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
