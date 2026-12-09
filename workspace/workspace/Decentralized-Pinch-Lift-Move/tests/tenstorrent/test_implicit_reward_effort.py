"""ovphysx 없이도 원본 implicit PD 추정의 단위 변환과 포화 계약을 검사한다."""
import numpy as np


def test_degree_gains_equal_radian_law_and_respect_effort_bound():
    # native 모듈 import는 실제 SDK가 있는 별도 통합 진단에서 검사한다.
    import ast
    from decplm_mujoco.paths import ROOT
    path=ROOT/'decplm_mujoco/physx_reward_env.py';tree=ast.parse(path.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='implicit_effort_degrees')
    scope={'np':np};exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),scope)
    q=np.array([-.4,.1,.2]);dq=np.array([.8,-.3,0.]);target=np.array([-.3,.2,2.])
    expected=np.clip(200*(target-q)-25*dq,-9.8,9.8)
    actual=scope['implicit_effort_degrees'](np.degrees(q),np.degrees(dq),np.degrees(target),
        np.radians(200.),np.radians(25.),9.8)
    np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)
    assert actual[2]==9.8 and np.all(np.abs(actual)<=9.8)
