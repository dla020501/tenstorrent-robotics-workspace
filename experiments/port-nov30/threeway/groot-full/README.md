# NVIDIA GR00T N1.5 original policy control

Both trials used NVIDIA's unmodified n1.5-release source, the three original NVIDIA base checkpoint shards and the same recorded episode 0, step 0 observation from the repository's robot_sim.PickNPlace dataset. In both environments all three original calls stopped during model construction when the upstream Eagle configuration imported flash_attn in radio_model.py. No policy output, loss, training step or robot rollout was obtained. The NPU's PCIe link was verified from the running process's device handle. The stock trial did not execute an NPU model kernel.

The base is distinct from the vrfai LIBERO Object fine-tune packaged for vla.cpp. The prior changh95 CPU run executed a separate port on 50 observations and its metrics are included only to identify that run.

On the TT PJRT host, run `./prepare.sh`, set `GROOT_CHECKPOINT` to the local HF snapshot of `nvidia/GR00T-N1.5-3B` revision `869830fc749c35f34771aa5209f923ac57e4564e`, and execute `./run.sh cpu`, then `./run.sh stock`. The script expects the tested virtual environment at /opt/venvs/forge. The stock selector and expected OS node in run.sh are for this host. Checkpoint file sizes are validated on each launch; SHA256 checksums are included in fixture/weights_verified.json. A real observation, runner source, versions and error tracebacks accompany this archive.
