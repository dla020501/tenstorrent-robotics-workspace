"""Recheck original 250 FM gradient gates with FP64 metrics, no NPU access."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/fm_resident_expert_training')
    parent=json.loads((root/'result.json').read_text())
    source=root/'gradients.pt'
    gradients=torch.load(source,weights_only=True,mmap=True,map_location='cpu')
    assert set(gradients['actual'])==set(gradients['expected']) and len(gradients['actual'])==250
    errors={}
    for name,actual in gradients['actual'].items():
        a,b=actual.double().flatten(),gradients['expected'][name].double().flatten()
        an,bn=a.norm(),b.norm()
        nrmse=float((a-b).norm()/bn.clamp_min(1e-30))
        cosine=float(torch.dot(a,b)/(an*bn).clamp_min(1e-30))
        assert bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        errors[name]={'nrmse_fp64':nrmse,'cosine_fp64':cosine,'original_fp32':parent['gradient_errors'][name],
                      'passed':nrmse<=0.08 and cosine>=0.995}
    failures=[name for name,error in errors.items() if not error['passed']]
    report={'audit_completed':True,'npu_executions':0,'scope':__doc__,
        'gradient_gate_passed':not failures,'gradient_gate_failures':failures,
        'same_failed_gates_as_original_fp32':set(failures)==set(parent['gradient_gate_failures']),
        'thresholds':{'gradient_nrmse':0.08,'gradient_cosine':0.995},
        'parent_pid':parent['pid'],'source_sha256':{str(source):hashlib.file_digest(source.open('rb'),'sha256').hexdigest()},
        'gradient_errors':errors}
    output=Path('/data/s2/minseok/rdt2-assets/evidence/fm_gradient_fp64_audit');output.mkdir(exist_ok=True)
    (output/'result.json').write_text(json.dumps(report,indent=2))
    assert report['same_failed_gates_as_original_fp32']
    print(json.dumps({key:value for key,value in report.items() if key!='gradient_errors'},indent=2))
    print(json.dumps({name:errors[name] for name in failures},indent=2))


if __name__=='__main__':main()
