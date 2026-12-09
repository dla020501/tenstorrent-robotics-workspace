"""CPU-only memfd holder; launch replay only after the native parent exits."""
import json
import hashlib
import os
import select
import subprocess
import sys
import time
from pathlib import Path


def main(parent_pid=None,checkpoint_fd=None):
    root=Path('/data/s2/minseok/rdt2-assets/evidence/full_vq_offload_device')
    root.mkdir(exist_ok=True)
    native=None
    if parent_pid is None:
        checkpoint_fd=os.memfd_create('rdt2-full-vq-step1',os.MFD_CLOEXEC)
        with (root/'native.log').open('w') as log:
            native=subprocess.Popen([sys.executable,'-c',f'from tenstorrent.verify_full_vq_offload_device import run; run(checkpoint_fd={checkpoint_fd})'],
                pass_fds=(checkpoint_fd,),stdout=log,stderr=subprocess.STDOUT)
        parent_pid=native.pid
    pidfd=os.pidfd_open(parent_pid);poll=select.poll();poll.register(pidfd,select.POLLIN)
    record={'pid':os.getpid(),'parent_pid':parent_pid,'stage':'waiting for native parent exit','device_files':[],
        'holder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (root/'handoff.json').write_text(json.dumps(record,indent=2))
    # Attach to a run started before the holder was introduced. Future runs
    # pass their anonymous file directly before opening any NPU context.
    if checkpoint_fd is None:
        while not poll.poll(1000):
            parent=json.loads((root/'result.json').read_text())
            if not parent.get('checkpoint_bytes'):continue
            matches=[p for p in Path(f'/proc/{parent_pid}/fd').iterdir() if 'memfd:rdt2-full-vq-step1' in os.readlink(p)]
            assert len(matches)==1,matches
            checkpoint_fd=os.open(matches[0],os.O_RDONLY)
            break
        assert checkpoint_fd is not None,'parent exited before checkpoint completion'
    while not poll.poll(1000):pass
    if native is not None:assert native.wait()==0
    os.close(pidfd)
    parent=json.loads((root/'result.json').read_text());assert parent['execution_completed']
    for step in parent['steps']:
        assert step['checked_updates']==729
        assert step['optimizer_max_abs']['master_weights']<=5e-7
        assert step['optimizer_max_abs']['exp_avg']<=1e-7
        assert step['optimizer_max_abs']['exp_avg_sq']<=1e-9
    assert os.fstat(checkpoint_fd).st_size==parent['checkpoint_bytes']
    handles=[os.readlink(p) for p in Path('/proc/self/fd').iterdir() if p.exists() and os.readlink(p).startswith('/dev/tenstorrent/')]
    assert not handles,handles
    record['stage']='parent exited; starting fresh native replay';record['checkpoint_bytes']=parent['checkpoint_bytes']
    (root/'handoff.json').write_text(json.dumps(record,indent=2))
    start=time.monotonic()
    with (root/'resume.log').open('w') as log:
        subprocess.run([sys.executable,'-c',f'from tenstorrent.verify_full_vq_offload_device import main; main(resume=True,checkpoint_fd={checkpoint_fd})'],
            pass_fds=(checkpoint_fd,),stdout=log,stderr=subprocess.STDOUT,check=True)
    resumed=json.loads((root/'resume_result.json').read_text());assert resumed['fresh_process_exact']
    assert resumed['pid']!=parent_pid
    os.close(checkpoint_fd)
    parent['functional_full_parameter_training_passed']=True;parent['fresh_process_2916_states_exact']=True
    parent['volatile_checkpoint_released']=True
    (root/'result.json').write_text(json.dumps(parent,indent=2))
    record['stage']='fresh process replay passed; checkpoint released';record['resume_pid']=resumed['pid']
    record['replay_wall_seconds']=time.monotonic()-start;record['passed']=True
    (root/'handoff.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
