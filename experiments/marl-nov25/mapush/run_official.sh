set -eu
root=$(cd "$(dirname "$0")" && pwd)
source "$root/native_runtime.sh"
export WANDB_MODE=disabled
python -u "$root/native/official_entry.py" --task go1push_mid --num_envs 4 --seed 410 --algo ppo --checkpoint "$PWD/results/10-15-23_cuboid/checkpoints/rl_model_100000000_steps/module.pt" --test_mode calculator --sim_device cpu --pipeline cpu --rl_device cpu --headless
