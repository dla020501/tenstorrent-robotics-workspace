"""Audit emitted floating dtypes, vector op topology and recorded xla fallback for each real worker."""
from pathlib import Path
import json,re,os
ROOT=Path(__file__).resolve().parent
def audit():
    result={}
    for d in sorted(ROOT.glob('*-run')):
        if not (d/'worker.json').is_file():continue
        status=json.loads((d/'worker.json').read_text())
        assert status['device'].startswith('xla:') and status['fallback']==[],(d,status)
        out={}
        for p in sorted(d.glob('*.mlir')):
            s=p.read_text()
            bad=re.findall(r'(?:bf16|(?<!b)f16|f64|stablehlo\.dot(?:_general)?|stablehlo\.custom_call)',s)
            assert not bad and 'f32' in s,(p,bad)
            out[p.name]=dict(f32_nodes_or_references=s.count('f32'),mul=s.count('stablehlo.multiply'),add=s.count('stablehlo.add'),sub=s.count('stablehlo.subtract'),forbidden_f16_bf16_f64_or_dot=len(bad))
        result[d.name.removesuffix('-run')]=out
    pending=ROOT/'records'/('hlo-audit.'+str(os.getpid())+'.tmp');pending.write_text(json.dumps(result,indent=2));pending.replace(ROOT/'records/hlo-audit.json')
if __name__=='__main__':audit()
