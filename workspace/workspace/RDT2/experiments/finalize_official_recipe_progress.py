"""Freeze an unpublished review snapshot after three audited corrected updates.

Training continues independently. This only reads device-denied checkpoints,
refreshes local Site files and packages a credential-free review archive.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import math
import shutil
import subprocess
import tarfile
import time
from datetime import datetime,timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse,unquote
import torch


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[]

    def handle_starttag(self,tag,attrs):
        for key,value in attrs:
            if key in ['href','src']:self.links.append(value)


def compare_updates(root,step):
    initial=torch.load(root/'initial_weights.pt',weights_only=True,mmap=True)
    cpu=torch.load(root/f'cpu_weights_step{step:09d}.pt',weights_only=True,mmap=True)
    native=torch.load(root/f'native_weights_step{step:09d}.pt',weights_only=True,mmap=True)
    difference=reference=dot=nnorm=0.;cchanged=[];nchanged=[];different=[]
    for name,base in initial.items():
        c=cpu[name].double()-base.double();n=native[name].double()-base.double()
        difference+=float((n-c).square().sum());reference+=float(c.square().sum())
        nnorm+=float(n.square().sum());dot+=float((c*n).sum())
        if bool(c.count_nonzero()):cchanged.append(name)
        if bool(n.count_nonzero()):nchanged.append(name)
        if not torch.equal(cpu[name].float(),native[name]):different.append(name)
    row={'step':step,'controlled_run':'BF16_rotary_matched_fresh_initialization',
        'learned_delta_NRMSE':math.sqrt(difference/reference),'learned_delta_cosine':dot/math.sqrt(reference*nnorm),
        'CPU_learned_delta_norm':math.sqrt(reference),'native_learned_delta_norm':math.sqrt(nnorm),
        'CPU_changed_parameter_tensors':len(cchanged),'native_changed_parameter_tensors':len(nchanged),
        'different_parameter_tensors':len(different),'native_changed_names':nchanged,
        'scope':'actual updates relative to shared initialization, not diluted by unchanged model weights'}
    (root/f'learned_delta_step{step:09d}.json').write_text(json.dumps(row,indent=2)+'\n')
    return row


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    while not ((root/'first_two_update_audit_complete.json').exists() and (root/'native_activated_step3_validation.json').exists()):
        assert not (root/'native_failure.json').exists()
        time.sleep(5)
    native=json.loads((root/'native_progress.json').read_text())
    assert native['controlled_run']=='BF16_rotary_matched_fresh_initialization' and native['actual_optimizer_updates']>=3
    deltas=[compare_updates(root,step) for step in [1,2]]
    cpu=json.loads((root/'cpu_progress.json').read_text());runtime=json.loads((root/'runtime_status.json').read_text())
    for registration in ['cpu_registration.json','native_registration.json']:
        sources=json.loads((root/registration).read_text())['source_sha256']
        assert all(hashlib.file_digest(Path(name).open('rb'),'sha256').hexdigest()==sha for name,sha in sources.items())
    cpu_rows=[json.loads(line) for line in (root/'cpu_updates.jsonl').read_text().splitlines()]
    native_rows=[json.loads(line) for line in (root/'native_updates.jsonl').read_text().splitlines()]
    summary=json.loads((root/'current_run_summary.json').read_text())
    summary.update(snapshot_utc=datetime.now(timezone.utc).isoformat(),CPU_actual_updates=cpu['actual_optimizer_updates'],
        native_actual_updates=native['actual_optimizer_updates'],first_two_update_checkpoint_audits_completed=True,
        training_processes_continue=runtime['CPU_alive'] and runtime['NPU_alive'],learned_delta_comparisons=deltas,
        pairs=[{'step':i,'CPU_flow_loss_BF16':cpu_rows[i-1]['flow_loss'],
            'native_flow_loss_BF16':native_rows[i-1]['flow_loss_rounded_BF16'],
            'CPU_gradient_norm':cpu_rows[i-1]['gradient_norm'],'native_gradient_norm':native_rows[i-1]['gradient_norm']} for i in [1,2]],
        native_whole_update_seconds_observed=[row['seconds'] for row in native_rows],
        all_declared_training_sources_unchanged=True,activated_third_update_validation=json.loads((root/'native_activated_step3_validation.json').read_text()))
    (root/'current_run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    site=Path('/workspace/sites/rdt2-porting-status-20261108')
    subprocess.run(['python3','update_history.py'],cwd=site,check=True)
    dist=site/'dist';links=0
    for path in dist.glob('*.html'):
        content=path.read_text();assert content.count('id="research-tabs"')==1
        parser=LocalLinks();parser.feed(content)
        for href in parser.links:
            parsed=urlparse(href)
            if parsed.scheme or not parsed.path or parsed.path.startswith('/'):continue
            assert (path.parent/unquote(parsed.path)).is_file(),(path,href);links+=1
    for path in (dist/'history/official_recipe').glob('*.json'):json.loads(path.read_text())
    stage=Path('/data/s2/minseok/site-tools/rdt-official-recipe-progress-20261116')
    stage.mkdir(exist_ok=False)
    shutil.copytree(dist,stage/'site/dist');shutil.copy2(site/'update_history.py',stage/'site/update_history.py')
    shutil.copy2(site/'.openai/hosting.json',stage/'site/hosting.json')
    reports=stage/'evidence';reports.mkdir()
    for path in root.iterdir():
        if path.is_file() and path.suffix in ['.json','.jsonl','.patch','.txt','.yaml']:
            shutil.copy2(path,reports/path.name)
    for name in ['cpu_training.log','native_training.log','independent_audit.log','CPU_feature_partition_same_threads.log','CPU_feature_partition_buffer_dtype.log','official_rotary_metadata_comparison.log','activated_CPU_matched_buffers.log']:
        if (root/name).exists():shutil.copy2(root/name,reports/name)
    for folder in ['native_before_official_rotary_fix','native_attempt03_post_checkpoint_OOM','native_attempt02_gradient_reset_precision','native_attempt01_input_requires_grad','cpu_attempt03_batched_vision_memory','cpu_attempt04_sampling_memory_fix_preflight','activated_gradient_audit_matched_buffers','activated_corrected_gradient_audit']:
        source=root/folder
        if source.exists():
            target=reports/folder;target.mkdir()
            for path in source.iterdir():
                if path.is_file() and path.suffix in ['.json','.jsonl','.patch','.txt','.py','.log']:
                    shutil.copy2(path,target/path.name)
    repo=Path('/workspace/workspace/RDT2')
    for folder in ['experiments','tenstorrent']:
        for path in (repo/folder).rglob('*'):
            if path.is_file() and path.suffix in ['.py','.cpp','.hpp','.h','.patch']:
                target=stage/'source'/path.relative_to(repo);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    shutil.copy2(root/'BF16_loss_contract.pt',reports/'BF16_loss_contract.pt')
    (stage/'README.txt').write_text('UNPUBLISHED LOCAL PROGRESS REVIEW SNAPSHOT\nFull official training is NOT complete. Training processes are independent and continue.\nThis is not a saved/deployed Sites version. Public Site remains version20 due source-write project_not_found.\nLarge model weights, optimizer checkpoints, augmented input batches, official dataset and environments are omitted. Their IDs/checksums and local paths are in evidence.\nThe original2-update control used unmatched rotary buffers and is archived separately. Current root reports describe the corrected fresh-start run.\nThe CPU3 gradient reference NPU2 row points to the old control checkpoint SHA, not the new NPU2.\n')
    manifest={str(path.relative_to(stage)):hashlib.file_digest(path.open('rb'),'sha256').hexdigest() for path in sorted(stage.rglob('*')) if path.is_file()}
    (stage/'SHA256_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=stage.with_suffix('.tar.gz');assert not archive.exists()
    with tarfile.open(archive,'w:gz') as stream:stream.add(stage,arcname=stage.name)
    with tarfile.open(archive,'r:gz') as stream:
        members={member.name:member for member in stream.getmembers() if member.isfile()}
        for name,sha in manifest.items():assert hashlib.sha256(stream.extractfile(members[stage.name+'/'+name]).read()).hexdigest()==sha
    report={'completed':True,'scope':'unpublished progress snapshot after first3 audited corrected updates; training not complete',
        'snapshot_utc':summary['snapshot_utc'],'archive':str(archive),'archive_bytes':archive.stat().st_size,
        'archive_sha256':hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),
        'files_verified':len(manifest),'html_local_links_checked':links,'published':False,
        'training_processes_continue_at_snapshot':summary['training_processes_continue']}
    (root/'unpublished_progress_snapshot.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
