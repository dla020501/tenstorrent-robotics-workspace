"""All original C kinematic outputs from private FP64 state on device."""
import numpy as np
from .storage import ROOT
from .mujoco_precision_kinematics import OUTPUTS


class DeviceKinematics:
    def __init__(self, device, utils, real, integer, private_state, padded_doubles):
        import torch, ttnn
        if real.shape != (2048,) or real.dtype != np.float64 or integer.shape != (1024,) or integer.dtype != np.int32:
            raise ValueError('Complete original kinematic metadata required')
        if tuple(private_state.shape) != (1, 224) or private_state.dtype != ttnn.uint32 or padded_doubles != 3244:
            raise ValueError('Complete private state and original kinematic workspace required')
        self.device, self.utils, self.tt = device, utils, ttnn
        self.state = private_state
        self.real = ttnn.from_torch(torch.from_numpy(real.copy().view('uint32').reshape(2, 2048)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        self.integer = ttnn.from_torch(torch.from_numpy(integer.copy().reshape(1, 1024)), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        self.outputs = [ttnn.from_torch(torch.zeros(shape), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device) for _, shape in OUTPUTS]
        self.raw = ttnn.from_torch(torch.zeros((26, 256), dtype=torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    def __call__(self, visible_position):
        tt = self.tt
        if tuple(visible_position.shape) != (57,) or visible_position.dtype != tt.float32:
            raise ValueError('Original visible position ABI required; private FP64 position is authoritative')
        tensors = [self.state, self.real, self.integer, *self.outputs, self.raw]
        core = tt.CoreCoord(0, 0); cores = tt.CoreRangeSet([tt.CoreRange(core, core)])
        args = tt.RuntimeArgs(); args[0][0] = [tensor.buffer_address() for tensor in tensors]
        accessors = [value for tensor in tensors for value in tt.TensorAccessorArgs(tensor).get_compile_time_args()]
        kernel = tt.KernelDescriptor(kernel_source=str(ROOT / 'tt_isaac/kernels/mujoco_precision_kinematics_reader.cpp'),
            core_ranges=cores, compiler_include_paths=[str(ROOT / 'tt_isaac/kernels')], compile_time_args=accessors,
            runtime_args=args, config=tt.ReaderConfigDescriptor())
        cb = tt.CBDescriptor(total_size=65536, core_ranges=cores,
            format_descriptors=[tt.CBFormatDescriptor(buffer_index=0, data_format=tt.uint32, page_size=4096)])
        tt.generic_op(tensors, tt.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))
        return self.outputs
