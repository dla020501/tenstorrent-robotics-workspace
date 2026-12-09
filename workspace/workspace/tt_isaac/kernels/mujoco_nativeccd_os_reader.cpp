// Preserve double evaluation while reducing code size to the kernel-config limit.
#pragma GCC optimize ("Os", "fp-contract=off")
#include "mujoco_nativeccd_reader.cpp"
