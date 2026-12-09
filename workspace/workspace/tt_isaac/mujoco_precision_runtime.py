"""Native device FP64 integration with persistent exact state; no readback."""
import numpy as np
from .storage import ROOT


class DeviceIntegrator:
    def __init__(self, device, utils, joints, initial):
        import torch, ttnn
        if joints.dtype != np.int32 or joints.ndim != 2 or joints.shape[1] != 3 or len(joints) != 39:
            raise ValueError('All original 39 joint metadata rows required')
        self.device, self.utils, self.tt, self.torch = device, utils, ttnn, torch
        self.njnt = len(joints)
        metadata = np.zeros((1, 128), dtype='int32')
        metadata[0, :joints.size] = joints.ravel()
        self.joints = ttnn.from_torch(torch.from_numpy(metadata), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        self.state = self.upload_state(initial)
        self.outputs = [ttnn.from_torch(torch.zeros((1, width)), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
                        for width in (64, 64, 8)]

    def upload_state(self, initial):
        initial = np.asarray(initial)
        if initial.shape != (112,) or initial.dtype != np.float64 or not np.isfinite(initial).all():
            raise ValueError('Complete finite FP64 initial state required')
        return self.tt.from_torch(self.torch.from_numpy(initial.copy().view('uint32').reshape(1, 224)),
            dtype=self.tt.uint32, layout=self.tt.ROW_MAJOR_LAYOUT, device=self.device)

    def reset(self, initial):
        value = self.upload_state(initial)
        self.tt.copy(value, self.state)

    def __call__(self, acceleration):
        tt = self.tt
        if tuple(acceleration.shape) != (54,) or acceleration.dtype != tt.float32:
            raise ValueError('All original implicit generalized accelerations required')
        acceleration = tt.reshape(tt.to_layout(acceleration, tt.ROW_MAJOR_LAYOUT), (1, 54))
        acceleration = tt.pad(acceleration, [(0, 0), (0, 10)], 0.)
        tensors = [acceleration, self.state, self.joints, *self.outputs]
        core = tt.CoreCoord(0, 0)
        cores = tt.CoreRangeSet([tt.CoreRange(core, core)])
        args = tt.RuntimeArgs()
        args[0][0] = [t.buffer_address() for t in tensors] + [self.njnt]
        accessors = [value for t in tensors for value in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel = tt.KernelDescriptor(kernel_source=str(ROOT / 'tt_isaac/kernels/mujoco_precision_integrator_reader.cpp'),
            core_ranges=cores, compiler_include_paths=[str(ROOT / 'tt_isaac/kernels')], compile_time_args=accessors,
            runtime_args=args, config=tt.ReaderConfigDescriptor())
        cb = tt.CBDescriptor(total_size=8192, core_ranges=cores,
            format_descriptors=[tt.CBFormatDescriptor(buffer_index=0, data_format=tt.uint32, page_size=4096)])
        tt.generic_op(tensors, tt.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))
        position = tt.reshape(tt.slice(self.outputs[0], [0, 0], [1, 57], [1, 1]), (57,))
        velocity = tt.reshape(tt.slice(self.outputs[1], [0, 0], [1, 54], [1, 1]), (54,))
        clock = tt.reshape(tt.slice(self.outputs[2], [0, 0], [1, 1], [1, 1]), ())
        return [clock, position, velocity]
