"""Launch recorded Metal programs with TTNN; no compiler, copies or fallback."""
import hashlib
import json
from pathlib import Path

import ttnn


class NativeProgram:
    def __init__(self, manifest):
        self.program = json.loads(Path(manifest).read_text())
        for kernel in self.program['kernels']:
            assert hashlib.sha256(Path(kernel['path']).read_bytes()).hexdigest() == kernel['sha256']
        assert sum(c['total_size'] for c in self.program['cbs']) <= 1336 * 1024

    def __call__(self, *tensors):
        assert [list(t.shape) for t in tensors] == self.program['shapes']
        if 'io_dtypes' in self.program:
            assert all(t.dtype == getattr(ttnn, dtype) for t, dtype in zip(tensors, self.program['io_dtypes']))
        device = tensors[0].device()
        assert device is not None
        assert all(t.device() == device for t in tensors)
        gx, gy = self.program['grid']
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        accessor_args = []
        for tensor in tensors:
            accessor_args.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
        cb_indices = list(range(len(self.program['cbs'])))
        kernels = []
        noc_index = 0
        for kernel in self.program['kernels']:
            if kernel['thread'] == 'compute':
                config = ttnn.ComputeConfigDescriptor()
                for key, value in kernel['config'].items():
                    if key == 'math_fidelity':
                        value = getattr(ttnn.MathFidelity, value)
                    elif key == 'unpack_to_dest_mode':
                        value = [getattr(ttnn.UnpackToDestMode, name) for name in value]
                    setattr(config, key, value)
                compile_args = cb_indices
            else:
                config = ttnn.ReaderConfigDescriptor() if noc_index == 0 else ttnn.WriterConfigDescriptor()
                noc_index += 1
                compile_args = cb_indices + accessor_args
            kernels.append(ttnn.KernelDescriptor(kernel_source=kernel['path'], core_ranges=cores,
                compile_time_args=compile_args,
                common_runtime_args=[tensors[i].buffer_address() for i in kernel['tensor_indices']], config=config))
        cbs = [ttnn.CBDescriptor(total_size=cb['total_size'], core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb['buffer_index'],
                data_format=getattr(ttnn, cb['dtype']), page_size=cb['page_size'])])
            for cb in self.program['cbs']]
        return ttnn.generic_op(list(tensors), ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
