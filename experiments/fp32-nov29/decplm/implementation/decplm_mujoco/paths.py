from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().parent / 'assets'
OUTPUTS = ROOT / 'outputs' / 'tenstorrent'
RESOURCES = ROOT / 'drail_extensions/drail_extensions/research_bikram/resources/pretrained_policy'
HIGH_CHECKPOINT = RESOURCES / 'Go2-D1-MARL-Box-Reach-Touch-Lift-and-Move-Finetuning-Play-v0/team-osu/isaaclab/ectjv07i/model_latest.pt'
HIGH_EXPORTED = HIGH_CHECKPOINT.parent / 'exported/policy.pt'
LOW_EXPORTED = RESOURCES / 'Go2-Velocity-Spot-Reward-Arm-Play-v0/team-osu/isaaclab/9vggz6mt/exported/policy.pt'
