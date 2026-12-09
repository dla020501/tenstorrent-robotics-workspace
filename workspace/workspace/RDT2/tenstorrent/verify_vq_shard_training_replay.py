"""CPU-only NVMe checkpoint writer; serialize native VQ parent/replay jobs."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main(vision_dtype='float32',optimizer_oracle=True,language_compute_dtype='float32'):
    assert vision_dtype in ('float32','bfloat16')
    assert language_compute_dtype in ('float32','bfloat16')
    root=Path('/data/s2/minseok/rdt2-assets/evidence')/('vq_mlp_weight_gradient_shard_training_device' if language_compute_dtype=='float32' else
        'vq_fp32_vision_shard_training_device' if vision_dtype=='float32' else 'vq_bf16_shard_regression_device')
    root.mkdir(exist_ok=True)
    target=root/'step1.durable.checkpoint';temporary=target.with_name(target.name+'.tmp')
    assert shutil.disk_usage(root).free>=8292166656*16+16*1024*1024
    fd=os.open(temporary,os.O_CREAT|os.O_TRUNC|os.O_RDWR,0o600)
    (root/'durable_storage.json').write_text(json.dumps({'passed':False,'stage':'writing full regular-file checkpoint','path':str(target)},indent=2))
    report={'passed':False,'pid':os.getpid(),'stage':'running native shard parent','npu_bindings_imported':False,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cpu_optimizer_oracle_enabled':optimizer_oracle,'language_compute_dtype':language_compute_dtype}
    audit="""import glob,os
owners=[(fd,target) for fd in glob.glob('/proc/[0-9]*/fd/*')
        if (target:=os.path.realpath(fd)).startswith('/dev/tenstorrent')]
print('Root read-only device descriptor audit:',owners,flush=True)
assert not owners,owners
"""
    (root/'handoff.json').write_text(json.dumps(report,indent=2));start=time.monotonic()
    with (root/'native.log').open('w') as log:
        subprocess.run(['sudo','-n',sys.executable,'-c',audit],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([sys.executable,'-c',f'from tenstorrent.verify_vq_shard_training_device import run; run(checkpoint_fd={fd},vision_dtype={vision_dtype!r},optimizer_oracle={optimizer_oracle!r},language_compute_dtype={language_compute_dtype!r})'],
            pass_fds=(fd,),stdout=log,stderr=subprocess.STDOUT,check=True)
    parent=json.loads((root/'result.json').read_text());assert parent['execution_completed']
    assert os.fstat(fd).st_size==parent['checkpoint_bytes']
    os.fsync(fd);os.replace(temporary,target)
    directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY);os.fsync(directory);os.close(directory)
    os.close(fd)
    with target.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    storage={'passed':True,'bytes':target.stat().st_size,'sha256':digest,'path':str(target),
        'fsync_file':True,'fsync_directory':True,'atomic_replace':True,'npu_bindings_imported':False,
        'target_free_bytes':shutil.disk_usage(root).free}
    (root/'durable_storage.json').write_text(json.dumps(storage,indent=2))
    fd=os.open(target,os.O_RDONLY)
    report['parent_pid']=parent['pid'];report['stage']='parent exited; running fresh native shard replay'
    (root/'handoff.json').write_text(json.dumps(report,indent=2))
    with (root/'resume.log').open('w') as log:
        subprocess.run(['sudo','-n',sys.executable,'-c',audit],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([sys.executable,'-c',f'from tenstorrent.verify_vq_shard_training_device import run; run(resume=True,checkpoint_fd={fd},vision_dtype={vision_dtype!r},language_compute_dtype={language_compute_dtype!r})'],
            pass_fds=(fd,),stdout=log,stderr=subprocess.STDOUT,check=True)
    replay=json.loads((root/'resume_result.json').read_text());assert replay['fresh_process_resume_exact']
    assert replay['pid']!=parent['pid'];os.close(fd)
    parent.update(functional_shard_training_passed=True,fresh_process_resume_exact=True,durable_checkpoint_passed=True)
    parent['passed']=parent.get('independent_global_gradient_validation_passed',False)
    (root/'result.json').write_text(json.dumps(parent,indent=2))
    report.update(passed=True,stage='native shard replay from durable NVMe file passed',resume_pid=replay['pid'],wall_seconds=time.monotonic()-start,
        root_readonly_descriptor_audit_before_both_native_children=True)
    target.unlink();storage['test_checkpoint_removed_after_success']=True
    (root/'durable_storage.json').write_text(json.dumps(storage,indent=2))
    (root/'handoff.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
