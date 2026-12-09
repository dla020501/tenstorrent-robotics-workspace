"""Stop the registered RDT2 job and preserve its last committed checkpoint."""
import json
import os
import pickle
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def process_record(pid):
    result = subprocess.run(['ps','-p',str(pid),'-o','lstart=,args='],capture_output=True,text=True)
    return {'pid':pid,'signature':result.stdout.strip()} if result.returncode == 0 else None


def terminate(records, timeout=5):
    groups = []
    for record in records:
        if record is None or record != process_record(record['pid']):
            continue
        pid = record['pid']
        try:
            group = os.getpgid(pid)
            if group == pid and os.getsid(pid) == pid:
                os.killpg(pid,signal.SIGTERM)
                groups.append(pid)
            elif group not in groups:
                os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:
            continue
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        alive = [r for r in records if r is not None and process_record(r['pid']) == r]
        if not alive:
            return []
        time.sleep(.2)
    for record in alive:
        try:
            if process_record(record['pid']) == record:
                os.kill(record['pid'],signal.SIGKILL)
        except ProcessLookupError:
            continue
    return [r['pid'] for r in alive]


def main():
    base = Path('/data/s2/minseok/rdt2-assets/evidence')
    training = base/'official_recipe_20261116'
    parallel = base/'rdt2_x8_parallel_20261118'
    stop = parallel/'STOP_REQUESTED'
    report = {'requested_utc':datetime.now(timezone.utc).isoformat()}
    stop.write_text(json.dumps(report)+'\n')
    records = json.loads((training/'runtime_processes.json').read_text())
    report['forced_exit_pids'] = terminate([records['NPU'],*records.get('NPU_workers',{}).values(),records['CPU']])
    checkpoint = parallel/'parallel_latest.checkpoint'
    with checkpoint.open('rb') as stream:
        header = pickle.load(stream)['header']
    report.update(last_saved_step=header['updates'],next_input_batch=header['next_input_batch'],checkpoint=str(checkpoint))
    stop.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
