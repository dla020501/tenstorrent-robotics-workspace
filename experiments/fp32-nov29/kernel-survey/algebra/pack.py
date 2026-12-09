"""Collect raw, synchronized per-op outcomes and build a small reproducible archive."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

root=Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ops={}
    for path in sorted((root/'rows').glob('*.json')):
        row=json.loads(path.read_text())
        log=root/'logs'/(path.stem+'.log')
        row['raw_log_sha256']=sha(log)
        row['log_path']=str(log.relative_to(root))
        ir=root/'ir'/(path.stem+'.mlir')
        if ir.exists():
            row['stablehlo_sha256']=sha(ir)
            row['stablehlo_path']=str(ir.relative_to(root))
        lines=log.read_text(errors='replace').splitlines()
        row['compiler_errors']=[line for line in lines if 'loc(' in line and 'error:' in line]
        row['placement']=('failed_with_recorded_fallback' if row['final_fallbacks'] else 'failed') if not row['success'] else ('host_fallback_observed' if row['final_fallbacks'] else 'no_torch_xla_fallback_observed')
        ops[path.stem]=row
    assembled={
        'title':'Blackhole FP32 sampling, reduction and dense linear algebra',
        'tested':'2026-11-29 UTC','python_environment':'Torch 2.11.0+cpu, Torch-XLA 2.9.0+git56f8e61, PJRT TT 1.4.0',
        'physical_selector':19,'parallelism':'One device-facing job at a time on chip 19 under flock; different chips shared the host.',
        'options':{'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
        'fixed_inputs':'CPU torch.float32. Four SPD 6x6 matrices, 4x6x3 RHS, 4x6 vectors, four probabilities, 4096 common uniform samples. Seed 199511. Returned indices/status tensors remain integer.',
        'measurement':'Warm input transfers were synchronized before clearing metrics. Runtime fallback lists captured after dispatch, at sync before readback, and after host readback where available. Errors are compared in CPU torch.float32. Native random samples use independent draws and are compared to intended probabilities with total variation distance.',
        'control':'Reference CPU native routines use their usual float32 library paths. Independent CPU reconstruction residuals use FP32. Fallback metric covers registered torch-XLA dispatcher fallbacks, and does not identify every possible internal host-side activity.',
        'limits':'One chip, concrete static shapes and fixed inputs, one RNG seed. Lowerings of other versions, gradients, timing and rollout success have not been tested by this survey.',
        'evidence_by_operation':ops,
        'source_audit':'source.json contains pinned installed-source locations, the repo head observed on November 29, 2026, and line-numbered matches. The head commits were not run on the device.',
        'source_delta':'The measured tt-mlir source lacks the StableHLOToTTIRWhileOpConversionPattern in its primary conversion file. The November head defines and registers that pattern. Reproduction of the nested SVD loop on the head build is unverified. The installed and current Tenstorrent pytorch-xla native registration YAML files have the same SHA-256.',
        'cdf_scope':'The three invalid IDs are from the explicit inverse-CDF example using unmodified cumulative probabilities. The public torch.multinomial and Categorical.sample test returned 4096 valid category IDs each.'
    }
    (root/'algebra-results.json').write_text(json.dumps(assembled,indent=2,allow_nan=False)+'\n')
    files=[root/n for n in ['README.md','probe.py','run.sh','pack.py','source_audit.py','source.json','algebra-results.json']]
    files.extend((root/'rows').glob('*.json'))
    files.extend((root/'logs').glob('*.log'))
    files.extend((root/'ir').glob('*.mlir'))
    archive=root/'algebra-evidence.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in files:z.write(path,path.relative_to(root))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None

if __name__=='__main__':main()
