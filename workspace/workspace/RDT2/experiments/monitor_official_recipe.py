"""Track the CPU input producer and the currently registered NPU workers."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from experiments.stop_official_recipe_training import terminate


def same_process(record):
    result=subprocess.run(['ps','-p',str(record['pid']),'-o','lstart=,args='],capture_output=True,text=True)
    return result.returncode==0 and result.stdout.strip()==record['signature']


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    migration=root.parent/'rdt2_x8_parallel_20261118'/'migration_checkpoint_ready.json'
    stop=migration.parent/'STOP_REQUESTED'
    previous=None
    while True:
        records=json.loads((root/'runtime_processes.json').read_text())
        cpu=json.loads((root/'cpu_progress.json').read_text());native=json.loads((root/'native_progress.json').read_text())
        cpu_alive=same_process(records['CPU'])
        npu_alive=same_process(records['NPU'])
        workers={rank:same_process(record) for rank,record in records.get('NPU_workers',{}).items()}
        if workers:
            npu_alive=npu_alive and all(workers.values())
        checkpoint=json.loads(migration.read_text()) if migration.exists() else {}
        handoff=(not workers and not npu_alive and checkpoint.get('source_PID')==records['NPU']['pid']
                 and native.get('migration_checkpoint')==checkpoint.get('checkpoint')
                 and 'migration_checkpoint' in native)
        next_step=native['actual_optimizer_updates']+1
        next_batch=(root/'inputs'/f'batch_{next_step:09d}.pt').exists()
        state={'utc':datetime.now(timezone.utc).isoformat(),'CPU_alive':cpu_alive,'NPU_alive':npu_alive,
            'CPU_actual_optimizer_updates':cpu['actual_optimizer_updates'],'NPU_actual_optimizer_updates':native['actual_optimizer_updates'],
            'CPU_stage':cpu['stage'],'NPU_stage':native['stage'],
            'full_training_complete':bool(native['completed'] and (workers or cpu['completed']))}
        if workers:
            state.update(CPU_alive=False,NPU_workers_alive=workers,input_producer_alive=cpu_alive,next_input_step=next_step,
                next_input_ready=next_batch,input_supply_interrupted=not cpu_alive and not next_batch)
            if npu_alive and native.get('pid')!=records['NPU_workers'].get('0',{}).get('pid'):
                state['NPU_stage']=f'{len(workers)} NPU workers starting from the committed checkpoint'
        if handoff:
            state['NPU_stage']='verified checkpoint; waiting for replacement workers'
        if stop.exists():
            state.update(stop_requested=True,NPU_stage='user requested stop; last committed checkpoint preserved')
        tmp=root/'runtime_status.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.rename(root/'runtime_status.json')
        key=(cpu_alive,npu_alive,handoff,cpu['actual_optimizer_updates'],native['actual_optimizer_updates'],next_batch)
        if key!=previous:print(json.dumps(state),flush=True);previous=key
        if not npu_alive and not handoff and not native['completed'] and not stop.exists():
            (root/'native_failure.json').write_text(json.dumps({'worker_exited':True,'last_progress':native,'record':records['NPU']},indent=2)+'\n')
        # The x8 workers can finish queued inputs when the producer exits.
        if not workers and not cpu_alive and not cpu['completed'] and npu_alive:
            (root/'CPU_failure.json').write_text(json.dumps({'worker_exited':True,'last_progress':cpu,'record':records['CPU']},indent=2)+'\n')
            assert same_process(records['NPU'])
            os.kill(records['NPU']['pid'],signal.SIGINT)
        if workers and native['completed'] and cpu_alive:
            terminate([records['CPU']])
        if not cpu_alive and not npu_alive and not handoff:break
        time.sleep(5)


if __name__=='__main__':main()
