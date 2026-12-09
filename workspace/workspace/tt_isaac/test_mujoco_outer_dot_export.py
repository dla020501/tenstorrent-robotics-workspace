from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac.mujoco_outer_dot_export import transform
SOURCE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/batch-newton-exact-linear-v1/linear/codegen/graph_0/main.py'

def test_two_closed_hessian_products_only():
    result,records=transform(SOURCE.read_text())
    assert [(r['rows'],r['width']) for r in records]==[(11664,228),(11664,192)]
    assert 'ttnn_multiply_32 =' not in result and 'ttnn_multiply_34 =' not in result
    assert 'ttnn_multiply_29 =' in result and result.count(' = outer_dot(')==2

@pytest.mark.parametrize('mutation',['product-dtype','padding','escape','shape','side-effect'])
def test_changed_semantics_rejected(mutation):
    s=SOURCE.read_text()
    if mutation=='product-dtype':
        line=next(l for l in s.splitlines() if 'ttnn_multiply_32 =' in l);s=s.replace(line,line.replace('FLOAT32','BFLOAT16'))
    if mutation=='padding':
        line=next(l for l in s.splitlines() if 'ttnn_pad_4 =' in l);s=s.replace(line,line.replace('0.0,','1.0,'))
    if mutation=='escape':s=s.replace('return [ttnn_add_45, ttnn_subtract_4]','return [ttnn_add_45, ttnn_multiply_32]')
    if mutation=='shape':s=s.replace('[11664, 228]','[11663, 228]')
    if mutation=='side-effect':s=s.replace('    ttnn_reshape_47 =','    unexpected_side_effect()\n    ttnn_reshape_47 =')
    with pytest.raises(AssertionError):transform(s)
