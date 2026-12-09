"""Generate the two-robot playback mesh and nominal randomized 2 kg scene from the upstream USD."""
from decplm_mujoco.convert_assets import DEFAULT_SOURCE, DEFAULT_OUTPUT, convert
from decplm_mujoco.paths import OUTPUTS
from decplm_mujoco.physx_reference_scene import build_scene

if __name__ == '__main__':
    destination=OUTPUTS/'reproduction/physx_reference/scene-evaluation-material-v2-2kg.usdc'
    destination.parent.mkdir(parents=True,exist_ok=True)
    convert(DEFAULT_SOURCE,DEFAULT_OUTPUT)
    build_scene(destination,box_mass=2.,unique_materials=True)
