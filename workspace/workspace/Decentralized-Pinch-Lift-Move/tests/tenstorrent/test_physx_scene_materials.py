"""원본 지면/box의 multiply 재질이 독립 PhysX 장면에 유지되는지 검사한다."""
from pxr import Usd,UsdPhysics,UsdShade
from decplm_mujoco.physx_reference_scene import build_scene
from decplm_mujoco.paths import ROOT


def test_ground_payload_material_modes_match_released_task(tmp_path):
    source=ROOT/'drail_extensions/drail_extensions/research_bikram'
    terrain=(source/'tasks/go2_d1_box_saw/go2_d1_marl_box_reach/low_level_locomotion_env_cfg.py').read_text()
    assert 'friction_combine_mode="multiply"' in terrain
    original=Usd.Stage.Open(str(source/'assets/usds/cube/cube.usda'))
    original_modes=[p.GetAttribute('physxMaterial:frictionCombineMode').Get() for p in original.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI)]
    assert original_modes==['multiply']
    # 실제 shape에 바인딩된 재질과 schema를 확인한다.
    stage=Usd.Stage.Open(str(build_scene(tmp_path/'scene.usdc',box_mass=2.,unique_materials=True)))
    for path in ['/World/Ground/Shape','/World/Payload/Shape']:
        material,_=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial(materialPurpose='physics')
        assert material
        p=material.GetPrim()
        # usd-core만 있는 검사 환경에서는 NVIDIA codeless schema가 미등록이다.
        # GetAppliedSchemas는 미등록 이름을 숨기므로 저장된 apiSchemas를 검사한다.
        assert 'PhysxMaterialAPI' in p.GetMetadata('apiSchemas').GetAppliedItems()
        assert p.GetAttribute('physxMaterial:frictionCombineMode').Get()=='multiply'
        assert p.GetAttribute('physxMaterial:restitutionCombineMode').Get()=='multiply'
        assert UsdPhysics.MaterialAPI(p).GetStaticFrictionAttr().Get()==1.
