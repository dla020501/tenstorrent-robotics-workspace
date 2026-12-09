"""Continue the registered local experiment after its live training process.

Training sources stay immutable until its final hash check. The already
reviewable Euler precision patch is applied afterward, before native sampling
qualification and paired policy evaluation. Every subprocess failure stops
the pipeline and leaves its logs/results for diagnosis.
"""
import hashlib
import json
import shutil
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path


def audit_device_owners(root,label):
    code="import glob,os,json;print(json.dumps([{'pid':int(p.split('/')[2]),'device':os.path.realpath(p)} for p in glob.glob('/proc/[0-9]*/fd/*') if os.path.exists(p) and os.path.realpath(p).startswith('/dev/tenstorrent/')]))"
    result=subprocess.run(['sudo','-n','python3','-c',code],capture_output=True,text=True,check=True)
    rows=json.loads(result.stdout)
    (root/f'fd_audit_{label}.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'holders':rows},indent=2)+'\n')
    assert all(row['device']!='/dev/tenstorrent/5' for row in rows),rows


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    target=root/'continuation.json';assert not target.exists()
    holders=json.loads((root/'training_fd_audit.json').read_text())['holders']
    owners={row['pid'] for row in holders if row['device']=='/dev/tenstorrent/5'};assert len(owners)==1
    pid=owners.pop();process_path=Path(f'/proc/{pid}')
    assert b'experiments.train_reactive_autocast_native' in (process_path/'cmdline').read_bytes()
    report={'scope':__doc__,'completed':False,'stage':'waiting for active native training to finish',
        'training_pid':pid,'started_utc':datetime.now(timezone.utc).isoformat()}
    target.write_text(json.dumps(report,indent=2)+'\n')
    while process_path.exists():time.sleep(10)
    training=json.loads((root/'training.json').read_text())
    assert training['completed'] and training['actual_optimizer_updates']==250 and training['all_declared_sources_unchanged']
    for name,digest in training['source_sha256'].items():assert hashlib.file_digest(Path(name).open('rb'),'sha256').hexdigest()==digest
    report['stage']='applying the separate inference timestep precision fix'
    target.write_text(json.dumps(report,indent=2)+'\n')
    patch=root/'evaluation_sampling_fix_pending.patch'
    before=hashlib.file_digest(Path('tenstorrent/autocast_fm.py').open('rb'),'sha256').hexdigest()
    subprocess.run(['git','apply','--check',str(patch)],check=True)
    subprocess.run(['git','apply',str(patch)],check=True)
    shutil.copy2(patch,root/'evaluation_sampling_fix.patch')
    report.update(sampling_fix_applied_after_training_source_guard=True,training_fm_source_sha256=before,
        inference_fm_source_sha256=hashlib.file_digest(Path('tenstorrent/autocast_fm.py').open('rb'),'sha256').hexdigest())
    target.write_text(json.dumps(report,indent=2)+'\n')
    with (root/'checkpoint_audit_final.log').open('w') as log:
        subprocess.run(['/data/s2/minseok/rdt-paper-cpu/rdt2-official-venv/bin/python','-m','experiments.audit_reactive_native_checkpoint'],stdout=log,stderr=subprocess.STDOUT,check=True)
    audit_device_owners(root,'before_sampling_qualification')
    with (root/'native_sampling.log').open('w') as log:
        subprocess.run(['.venv-train/bin/python','-m','experiments.verify_reactive_sampling_native'],stdout=log,stderr=subprocess.STDOUT,check=True)
    sample=json.loads((root/'native_sampling.json').read_text());assert sample['completed'] and sample['actual_grid_bitwise_equal_CPU']
    followup=json.loads((root/'sampling_precision_followup.json').read_text())
    followup.update(fixed_after_training_completed=True,native_grid_verified=sample['native_grid'],
        current_native_sampling_grid='BF16, observed equal to the successful CPU grid',
        same_input_action_comparison=sample['comparisons'])
    (root/'sampling_precision_followup.json').write_text(json.dumps(followup,indent=2)+'\n')
    report['stage']='paired CPU and native closed-loop evaluation'
    target.write_text(json.dumps(report,indent=2)+'\n')
    audit_device_owners(root,'before_native_rollouts')
    with (root/'cpu_rollouts_native_weights.log').open('w') as cpu_log,(root/'native_rollouts.log').open('w') as native_log:
        cpu=subprocess.Popen(['/data/s2/minseok/rdt-paper-cpu/rdt2-official-venv/bin/python','-m','experiments.evaluate_native_reactive_weights_cpu'],stdout=cpu_log,stderr=subprocess.STDOUT)
        subprocess.run(['.venv-train/bin/python','-m','experiments.evaluate_reactive_autocast_native'],stdout=native_log,stderr=subprocess.STDOUT,check=True)
        assert cpu.wait()==0
    audit_device_owners(root,'after_all_rollouts')
    for name in ['native_rollouts.json','cpu_rollouts_native_weights.json']:assert json.loads((root/name).read_text())['completed']
    subprocess.run(['/opt/venvs/tools/bin/python','-m','experiments.plot_matched_training'],check=True)
    subprocess.run(['python3','update_history.py'],cwd='/workspace/sites/rdt2-porting-status-20261108',check=True)
    report.update(completed=True,stage='registered training-control and CPU/native paired rollouts complete',
        finished_utc=datetime.now(timezone.utc).isoformat(),publication='Existing Site still rejects source credentials with project_not_found; local report updated only')
    target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
