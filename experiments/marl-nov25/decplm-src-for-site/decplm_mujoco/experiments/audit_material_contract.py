"""지면/box의 실제 USD 바인딩과 원본 task의 마찰 결합 모드를 대조한다."""
import hashlib
import json
from pxr import Usd,UsdShade
from ..paths import OUTPUTS
from ..report import atomic_json


def scene_material_contract(path):
    path=str(path);stage=Usd.Stage.Open(path);rows=[]
    for name in ['/World/Ground/Shape','/World/Payload/Shape']:
        material,_=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(name)).ComputeBoundMaterial(materialPurpose='physics')
        prim=material.GetPrim();schemas=prim.GetMetadata('apiSchemas').GetAppliedItems()
        mode=prim.GetAttribute('physxMaterial:frictionCombineMode').Get() if 'PhysxMaterialAPI' in schemas else None
        rows.append({'shape':name,'material':str(prim.GetPath()),'api_schemas':schemas,
            'authored_friction_combine_mode':mode,'sdk_effective_mode':mode or 'average',
            'static_friction':prim.GetAttribute('physics:staticFriction').Get(),
            'dynamic_friction':prim.GetAttribute('physics:dynamicFriction').Get()})
    return {'scene':path,'scene_sha256':hashlib.sha256(open(path,'rb').read()).hexdigest(),
        'source_expected_mode':'multiply','shapes':rows,'passed':all(r['sdk_effective_mode']=='multiply' for r in rows),
        'scope':'작성된 USD 재질·바인딩 계약. 엔진 접촉 계수나 전체 궤적 동등성 측정을 대신하지 않는다.'}


def main():
    root=OUTPUTS/'reproduction/physx_reference'
    before=scene_material_contract(root/'scene-evaluation-randomized-2kg.usdc')
    after=scene_material_contract(root/'scene-evaluation-material-v2-2kg.usdc')
    if before['passed'] or not after['passed']:raise RuntimeError('예상한 수정 전/후 재질 계약과 다릅니다.')
    result={'before':before,'after':after,'paper_reproduced':False,
        'source_references':['drail_extensions/drail_extensions/research_bikram/tasks/go2_d1_box_saw/go2_d1_marl_box_reach/low_level_locomotion_env_cfg.py:65',
                             'drail_extensions/drail_extensions/research_bikram/assets/usds/cube/cube.usda'],
        'sdk_documentation':'https://nvidia-omniverse.github.io/PhysX/ovphysx/latest/population/PhysxMaterialAPI.html',
        'known_example':{'robot_coefficient':.5,'ground_coefficient':1.,'average':.75,'multiply':.5},
        'old_evaluation_status':'수정 전 장면 결과는 원본 조건 재현이 아닌 진단으로 보존한다.'}
    atomic_json(OUTPUTS/'reproduction/material_contract.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
