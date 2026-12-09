# MAPush upper-level PPO on Blackhole FP32 SFPU

The measured policy/critic update, Gaussian PPO and Adam run on one Blackhole, physical chip 13. Inputs are 256 actual upper-level PhysX transitions. The checkpoint's optimizer counters begin at 9990. The action and value networks, bias and LayerNorm gradient sums, safe ratio, clipping, normalization and Adam operations are in train_vector.py and vector_ops.py. The CPU control uses the same expression. The archived author_updates.pt reference was obtained separately from the original PyTorch/OpenRL implementation on the same 256 samples. Only training and evaluation of the upper policy are assigned to the accelerator. Source tables, pose/DOF traces and 32 episode files identify both the train and evaluate backend. Each of the two paired videos is a visualization of the respective recorded Isaac Gym poses in MuJoCo; neither uses re-simulated trajectories. The final upper waypoint display after timeout may be post-reset. Goal success uses the underlying environment finished_buf and pre-reset physical distance <1 m.

The source and evidence ZIPs share a root. Prepare the source checkout, published model checkpoints and Isaac Gym Preview 4 Python 3.8 CPU environment using runtime/. The full Python/PJRT environments, the external MAPush resources/URDFs and proprietary simulator binary are separately supplied. Set MAPUSH_NATIVE_ENV to your native runtime activation script, MAPUSH_ROOT to the MAPush checkout and TT_BUNDLE_ENV to your Python 3.12 OpenRL/visualization environment. xla.sh expects Forge under /opt/venvs/forge. Use an idle chip via MAPUSH_CHIP. Outputs are overwritten on rerun.

```sh
mkdir -p cache/tmp cache/xla_metal logs
./xla.sh train_vector.py cpu
./xla.sh train_vector.py xla
./run.sh native_upper/eval_vector.py cpu resident_cpu_vector resident_xla_vector
./run.sh native_upper/eval_vector.py xla resident_cpu_vector resident_xla_vector
./xla.sh precision.py
./run.sh native_upper/render_native.py native_upper/seed2026_cpu_resident_xla_vector_1.npz native_upper/seed2026_xla_resident_xla_vector_1.npz --workers 2
./xla.sh package.py
```

Code and source revisions are available from [MAPush](https://github.com/collaborative-mapush/MAPush/tree/0e61e1bac03ed42300b48bb988d4a5b87cdee13b), [TT device usage](https://github.com/tenstorrent/skills/blob/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3/plugins/tt-model-bringup/skills/tt-device-usage/SKILL.md) and [TT precision review](https://github.com/tenstorrent/skills/blob/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3/skills/models/tt-precision-review/SKILL.md).
