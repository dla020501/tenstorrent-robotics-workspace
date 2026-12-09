# Four published VLA policies and an FP32 vector port

The CPU baseline and NPU arms share identical initialization, training samples, optimizer schedule, noise, cameras and environment initial state per policy. For GR00T and Octo, an external projection hook in ggml hands the actual target-layer weight and input tensor to a Unix socket; vla.cpp runs the remaining pretrained model. Two residual-head updates use real LIBERO demonstrations. In the historical root scripts these HDF5 targets promoted residual, square and mean to FP64; the fp32loss/ rerun explicitly casts targets before subtraction and validates all intermediate dtypes. The fixed action MAE was FP32 in both experiments. The separately saved inputs in generated/ can be used for isolated native-CPU, tree-CPU and tree-NPU comparisons. DreamVLA fine-tunes its own final DiT projection within the official architecture and evaluates the original wrapper using its temporal ensemble. SmolVLA fine-tunes its own action_out_proj with the LeRobot flow loss. In all four VLA experiments, SGD, losses and bias operations live in the host PyTorch process. Only the declared contractions use the external FP32 worker, including the weight gradient. Tensor dtype checks, HLO inspection, physical chip numbers and executed CPU fallback lists are stored per worker. Every MP4 is closed-loop LIBERO camera capture. One scenario per policy and two demonstration updates do not reproduce original training or population-level success.

The lean archives rely on local research environments. Check source revisions and weight checksums in provenance.json. Mount the original model checkpoints, site dependencies, tokenizers and data listed in provenance.json. Use a patched vla.cpp binary, its exact ggml patch and hook.h are provided; adjust its include path when building elsewhere. On the study host run from the archive root with links named build, src, downloads, tokens to /data/s2/minseok/vla7/, a dreamrun/checkpoints link to its frozen Dream assets, and writable logs, clips, results, generated and FP32_RUN directories. run.sh configures the PyTorch policy environment, the copied worker uses /opt/venvs/forge. Tenstorrent skills used included device usage and precision review (commit fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3).

```sh
mkdir -p logs clips results generated artifacts groot octo dream dream-eval smol
FP32_RUN="$PWD/groot" ./run.sh 4 groot residual_policy.py groot
FP32_RUN="$PWD/octo" ./run.sh 5 octo residual_policy.py octo
FP32_RUN="$PWD/dream" ./run.sh 6 dream dream_save.py
FP32_RUN="$PWD/dream-eval" ./run.sh 6 dream-group dream_evals.py
FP32_RUN="$PWD/smol" ./run.sh 7 smol smol_matched.py
```

Each pair in the camera filenames for Dream denotes train and evaluation backend. The clip index for the other models indexes CPU/CPU, NPU/NPU, CPU/NPU and NPU/CPU in that order. Start with an empty clips directory for new captures. Each model JSON links the source and raw evidence through its same-named artifacts folder entries.
