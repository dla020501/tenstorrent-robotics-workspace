"""Collect the executed port and drivers, plus lockable upstream sources and frozen shared inputs."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys
from decplm_mujoco.paths import ROOT, OUTPUTS, HIGH_CHECKPOINT, LOW_EXPORTED
from decplm_mujoco.convert_assets import DEFAULT_SOURCE

work=Path(__file__).resolve().parent
revision='b6be5668f09b2838c99c3976fc34489149ab589c'
skills='fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3'
official='https://github.com/osudrl/Decentralized-Pinch-Lift-Move/'
study='drail_extensions/drail_extensions/research_bikram/'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
paths=[p for p in (ROOT/'decplm_mujoco').glob('*.py') if p.stem not in ('history_report','work_report','reproduction','tt_xla_nn_fixes')]
paths+=[ROOT/'decplm_mujoco/experiments'/f'{f}.py' for f in ['verify_native_ppo','probe_native_ppo','probe_physx_reference','preflight_isaaclab','evaluate_physx_reference','render_physx_recording','audit_material_contract','batch_physx_evaluation']]
paths+=[ROOT/'requirements-tenstorrent.txt',ROOT/'requirements-physx-reference.txt',ROOT/'setup_tenstorrent.sh',ROOT/'decplm_mujoco/assets/ATTRIBUTION.md',ROOT/'decplm_mujoco/assets/validate_conversion.py']
paths+=[OUTPUTS/'reproduction/native_ppo_reference'/f for f in ['rollout.pt','cpu_update.pt','result.json']]
members={str(p.relative_to(ROOT)):p for p in paths}
for name in ['rollout.py','replay.py','score.py','compare_runs.py','divergence.py','action_trace_control.py','collect_evidence.py','rescore_history.py','run_online.sh','run_rollout.sh','run_matched.sh','render_clip.sh','run_replay.sh','same_environment.sh','prepare_inputs.py','REPRODUCE.txt','package_source.py']:
    members['nov25/'+name]=work/name
assets=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size,url=official+'blob/'+revision+'/'+str(p.relative_to(ROOT))) for p in [HIGH_CHECKPOINT,LOW_EXPORTED,DEFAULT_SOURCE]]
src=dict(official_revision=revision,checked_remote_head=revision,upstream_repository=official+'tree/'+revision,
    author_play=official+'blob/'+revision+'/'+study+'scripts/play.py',author_runtime_setup=official+'blob/'+revision+'/setup_conda_env.sh',
    author_train=official+'blob/'+revision+'/'+study+'scripts/train.py',author_paper='https://arxiv.org/html/2509.14342v3#S6.SS1',
    tenstorrent_skills=[f'https://github.com/tenstorrent/skills/blob/{skills}/{f}/SKILL.md' for f in ['plugins/tt-model-bringup/skills/tt-device-usage','skills/models/tt-precision-review']],
    tenstorrent_runtime=['https://github.com/tenstorrent/tt-xla','https://github.com/tenstorrent/tt-metal'],
    asset_sources=assets, runtime_packages={'cpu_torch':'2.14.1+cpu','matched_control_and_npu_torch':'2.11.0+cpu','torch_xla':'2.9.0+git56f8e61','pjrt_plugin_tt':'1.4.0','ovphysx':'0.6.3','ovstage':'0.2.0.377349','numpy':'1.26.4','mujoco':'3.3.2','usd_core':'26.8','physical_pcie_id':9,'kmd':'2.10.0','firmware':'19.13.1'},
    paper_deviations=['Published recipe uses 2,048 environments and staged pinch/lift/move curriculum. Short continuation here uses 2 environment instances and 4 PPO iterations.', 'No working Isaac Sim 4.5 / Isaac Lab / CUDA on this host. Independent CPU ovphysx plus MuJoCo kinematics/rendering. Published Gaussian noise and exact drop threshold are unavailable in the confirmed implementation.','Adam state, architecture and weights restored from public iteration 1074; link of this checkpoint to each paper constellation/contact-frame variant is unverified.'],
    files={name:{'sha256':sha(path),'bytes':path.stat().st_size} for name,path in members.items()})
(work/'sources.json').write_text(json.dumps(src,ensure_ascii=False,indent=2))
members['nov25/sources.json']=work/'sources.json'
with ZipFile(work/'decplm-source.zip','w',compression=ZIP_DEFLATED,compresslevel=6) as z:
    for name,path in sorted(members.items()):
        z.write(path,name)
