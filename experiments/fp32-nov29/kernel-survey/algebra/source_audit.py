"""Collect commit-pinned evidence for frontend fallbacks and compiler changes."""
import hashlib
import json
from pathlib import Path
import requests
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parent
installed = dict(front='56f8e61f32e1218b167ab08ab4015e2baaadf3b1',
            mlir='6b2d83bbee7bc60e8521b814368d32785df6cd73',
            metal='f1f4ff75579ebd7a69c7da52d45368f273026d85',pjrt='941a6b866a9284cadd4b33e3c4b0dc973b3e8ba5')
repos = dict(front='pytorch-xla',mlir='tt-mlir',metal='tt-metal',pjrt='tt-xla')
head = dict(front='a3fb00817690c82bef596c74243a213986c358a4',
            mlir='92210c8e0efa5b5e7c94952346cfb3d66d022416',
            metal='b8af3ccc3fc5c1b851c1b37bb50d1d18c6e34f56',pjrt='fdc3b7773674081b8f8c0698de3400d8d899dc8f')
patterns = {
    ('front','codegen/xla_native_functions.yaml'):['- linalg_cholesky_ex','- _linalg_solve_ex','- linalg_solve_triangular','- linalg_qr','- _linalg_eigh','- _linalg_svd','- multinomial'],
    ('front','torch_xla/csrc/aten_fallback.cpp'):['at::native::cpu_fallback(op, stack, true);','TORCH_LIBRARY_IMPL(_, XLA, m)'],
    ('front','torch_xla/csrc/aten_xla_type.cpp'):['XLANativeFunctions::multinomial(', 'tensor_methods::multinomial(', 'XLANativeFunctions::_linalg_svd(', 'XLANativeFunctions::_linalg_eigh('],
    ('front','torch_xla/debug/metrics.py'):['def executed_fallback_ops('],
    ('mlir','lib/Conversion/StableHLOToTTIR/StableHLOToTTIRPatterns.cpp'):['rewriter.replaceOpWithNewOp<ttir::CumSumOp>', 'class StableHLOToTTIRWhileOpConversionPattern','addWhileOpConversionPattern(ctx, patterns, typeConverter);'],
    ('mlir','lib/Conversion/TTIRToTTNN/TTIRToTTNN.cpp'):['rewriter.replaceOpWithNewOp<ttnn::CumSumOp>'],
    ('metal','ttnn/cpp/ttnn/operations/reduction/accumulation/device/accumulation_program_factory.cpp'):['const auto default_math_fidelity', '.fp32_dest_acc_en = true,'],
}
local = Path('/opt/venvs/forge/lib/python3.12/site-packages')
def get(pair):
    which, (key, path) = pair
    ref = (installed if which=='installed' else head)[key]
    repo= 'tenstorrent/' + repos[key]
    base = 'https://github.com/'+repo+'/blob/'+ref+'/'+path
    r=requests.get('https://raw.githubusercontent.com/'+repo+'/'+ref+'/'+path,timeout=25)
    r.raise_for_status()
    s=r.text.splitlines()
    markers={}
    for needle in patterns[(key,path)]:
        matches=[i for i,l in enumerate(s,1) if needle in l]
        markers[needle]={'matches':matches,'url':base+'#L'+str(matches[0]) if matches else None}
    sha=hashlib.sha256(r.content).hexdigest()
    result={'path':path,'pin':base,'sha256':sha,'line_count':len(s),'symbols_in_this_file':markers}
    target=(local/'pjrt_plugin_tt/tt-metal'/path) if key=='metal' else local/path
    if which=='installed' and target.is_file():
        result['matches_installed_file_bytes']=hashlib.sha256(target.read_bytes()).hexdigest()==sha
    return which,key+'/'+path,result
def main():
    result={'installed_versions':installed,'upstream_head_observed_2026_11_29':head,'current_head_execution':'source inspection only','installed':{},'head':{}}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for which, path, r in pool.map(get,((w,p) for p in patterns for w in ['installed','head'])):
            result[which][path]=r
    (root/'source.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
