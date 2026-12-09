"""Offline TT-Lang lowering to Metal C++; this never executes a kernel."""
import json
import hashlib
import importlib.metadata
import shutil
import re
import os
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()
os.environ['TT_VISIBLE_DEVICES'] = '5'

import torch
import ttnn
from ttl.compiler_options import CompilerOptions
from ttl.ttl_api import _compile_kernel
from ttl.kernel_runner import build_cb_descriptors
from ttl.dtype_utils import format_name_to_ttnn_dtype
from tenstorrent.kernels.rms_adaln import rms_adaln_forward, rms_adaln_grad_input, rms_adaln_grad_parameters
from tenstorrent.kernels.gated_residual import gated_residual_forward, gated_residual_backward
from tenstorrent.kernels.flow_loss import flow_mse_forward, flow_mse_backward
from tenstorrent.kernels.bf16_rms import bf16_rms_forward, bf16_rms_backward
from tenstorrent.kernels.bf16_silu import bf16_silu_forward, bf16_silu_backward
from tenstorrent.kernels.softmax_backward import fp32_softmax_forward, fp32_softmax_backward, fp32_flash_softmax, fp32_flash_inverse
from tenstorrent.kernels.row_dot import fp32_row_dot, fp32_row_dot_stream
from tenstorrent.kernels.column_sum import bf16_column_sum
from tenstorrent.fp32_reduction import native_fp32_sums


def lower_fusion(kernel, tensors, outputs, **kernel_kwargs):
    # Keep generated calls aligned with the runtime's real compute API. The
    # installed TT-Lang still emits the older reduce_uninit<true>() spelling;
    # current upstream TT-MLIR explicitly emits no template arguments instead:
    # lib/Conversion/TTKernelToEmitC/TTKernelToEmitC.cpp, ReduceUninitOp.
    header = Path(ttnn.__file__).parent / 'tt_metal/hw/inc/api/compute/reduce.h'
    text = header.read_text()
    assert 'bool is_fp32_dest_acc_en' in text, 'Use .venv-native: the older PJRT-bundled Metal reduction API is incompatible.'
    assert 'ALWI void reduce_uninit(std::uint32_t icb = 0)' in text
    compiled = _compile_kernel(kernel.__wrapped__, tuple(tensors), kernel_kwargs, (1, 1), [], [],
                               outputs, 'DRAM', True, 0,
                               fp32_dest_acc_en=True, target_arch='blackhole',
                               compiler_options=CompilerOptions(l1_budget=1336 * 1024,
                                   enable_fpu_binary_ops=False, strict_f32_acc=True,
                                   subblock_sync=True, maximize_dst=False))
    assert compiled is not None
    output = Path('outputs/tenstorrent/fusion_compile/native_api')
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, (path, thread) in enumerate(compiled.kernel_paths):
        original = Path(path).read_text()
        adapted = original.replace('reduce_uninit<true>();', 'reduce_uninit();')
        if kernel in (bf16_rms_forward, bf16_rms_backward, bf16_silu_forward, bf16_silu_backward, bf16_column_sum) and thread != 'compute':
            # These kernels use BF16 at every external boundary, while
            # their arithmetic/intermediate CBs remain FP32. All NOC literal
            # 4096 values here are tile byte strides/accessor page sizes.
            assert re.search(r'(size_t|int32_t) \w+ = 4096;', adapted)
            adapted = re.sub(r'\b4096\b', '2048', adapted)
        if thread == 'compute':
            adapted, reduction_cbs, _ = native_fp32_sums(adapted)
            if kernel in (bf16_rms_forward, bf16_rms_backward, bf16_silu_forward, bf16_silu_backward, bf16_column_sum):
                # copy_init/copy_tile_init are short op inits: they do not
                # reconfigure the unpacker's format. Mixed BF16 IO/FP32
                # intermediates must explicitly select each new source CB.
                adapted, changes = re.subn(
                    r'^([ \t]*)(copy_tile_init\(get_compile_time_arg_val\((\d+)\)\);)',
                    r'\1reconfig_data_format_srca(get_compile_time_arg_val(\3));\n\1\2',
                    adapted, flags=re.MULTILINE)
                assert changes > 0
            # After native reduction lowering every consumer is SFPU. Original
            # compiler annotations still classify some intermediate CBs as FPU
            # and leave their FP32 -> TF32 default format. Mark all real FP32
            # CBs, including sums later reused by the backward correction.
            fpu_cbs = {int(i) for i in re.findall(
                r'reduce_init<[^>]+>\(get_compile_time_arg_val\((\d+)\)', adapted)}
            assert not fpu_cbs
            config = compiled.kernel_configs[index]
            modes = list(config.unpack_to_dest_mode)
            modes.extend([ttnn.UnpackToDestMode.Default] * (64 - len(modes)))
            for cb_index, cb in enumerate(compiled.cb_configs):
                dtype = cb.tensor.dtype if hasattr(cb, 'tensor') else format_name_to_ttnn_dtype(cb.data_format)
                assert dtype == ttnn.float32
                modes[cb_index] = ttnn.UnpackToDestMode.UnpackToDestFp32
            config.unpack_to_dest_mode = modes
        digest = hashlib.sha256(adapted.encode()).hexdigest()
        destination = output / f'{kernel.__name__}_{thread}_{digest[:12]}.cpp'
        destination.write_text(adapted)
        paths.append((str(destination.resolve()), thread))
    compiled.kernel_paths = paths
    return compiled


def main():
    output = Path('outputs/tenstorrent/fusion_compile')
    output.mkdir(parents=True, exist_ok=True)
    results = []
    specs = [(kernel, count, outputs, 32, 32 if kernel in [flow_mse_forward, flow_mse_backward] else 1024, ttnn.float32)
             for kernel, count, outputs in [(rms_adaln_forward, 5, 1), (rms_adaln_grad_input, 5, 1),
                (rms_adaln_grad_parameters, 7, 3), (gated_residual_forward, 4, 1),
                (gated_residual_backward, 5, 2), (flow_mse_forward, 3, 1), (flow_mse_backward, 4, 1)]]
    for rows, width in [(32, 1024), (256, 128), (128, 128)]:
        specs.extend([(bf16_rms_forward, 2, 1, rows, width, ttnn.bfloat16),
                       (bf16_rms_backward, 3, 1, rows, width, ttnn.bfloat16)])
        specs.append((bf16_column_sum, 2, 1, rows, width, ttnn.bfloat16))
    specs.extend([(bf16_column_sum, 2, 1, 32, width, ttnn.bfloat16) for width in [32,4096]])
    for kernel,count in [(bf16_rms_forward,2),(bf16_rms_backward,3),(bf16_column_sum,2)]:
        specs.append((kernel,count,1,1536,1280,ttnn.bfloat16))
    specs.extend((bf16_column_sum,2,1,rows,width,ttnn.bfloat16)
                 for rows,width in [(1536,3840),(1536,3424),(384,5120),(384,3584)])
    specs.extend((bf16_column_sum,2,1,rows,width,ttnn.bfloat16) for rows in [416,448] for width in [3584,512])
    for kernel,count in [(bf16_silu_forward,2),(bf16_silu_backward,3)]:
        specs.append((kernel,count,1,1536,3424,ttnn.bfloat16))
        specs.append((kernel,count,1,416,18944,ttnn.bfloat16))
        specs.append((kernel,count,1,448,18944,ttnn.bfloat16))
    for width in [1024, 2048, 2816, 4096]:
        specs.extend([(bf16_silu_forward, 2, 1, 32, width, ttnn.bfloat16),
                      (bf16_silu_backward, 3, 1, 32, width, ttnn.bfloat16)])
    specs.append((fp32_softmax_backward, 3, 1, 256, 32, ttnn.float32))
    specs.append((fp32_softmax_forward, 3, 1, 256, 32, ttnn.float32))
    specs.extend([(kernel, 3, 1, 256, 416, ttnn.float32)
                   for kernel in [fp32_softmax_forward, fp32_softmax_backward]])
    specs.extend([(kernel,3,1,24576,1536,ttnn.float32)
                   for kernel in [fp32_softmax_forward,fp32_softmax_backward]])
    specs.extend([(kernel,3,1,11648,416,ttnn.float32)
                   for kernel in [fp32_softmax_forward,fp32_softmax_backward]])
    specs.extend([(kernel,3,1,12544,448,ttnn.float32)
                   for kernel in [fp32_softmax_forward,fp32_softmax_backward]])
    specs.append((fp32_flash_softmax, 3, 1, 256, 32, ttnn.float32))
    specs.append((fp32_flash_inverse, 2, 1, 256, 32, ttnn.float32))
    specs.extend([(fp32_row_dot, 3, 1, rows, width, ttnn.float32)
                  for rows, width in [(8192, 128), (32768, 32), (1024, 32), (256, 128),
                                      (106496, 128), (32768, 416), (425984, 32)]])
    specs.extend([(fp32_row_dot_stream, 3, 1, rows, width, ttnn.float32)
                  for rows, width in [(2048, 2048), (2048, 9216), (9216, 2048),
                                      (1024, 1024), (1024, 256), (32, 1024), (256, 1024)]])
    for kernel, count, outputs, rows, width, dtype in specs:
        row_dot = kernel in (fp32_row_dot, fp32_row_dot_stream)
        name = (kernel.__name__ if dtype == ttnn.float32 and not row_dot and width not in (416,448,1536)
                else f'{kernel.__name__}_{rows}_{width}')
        # BF16 boundary formats are emitted after FP32 lowering, avoiding the
        # pinned compiler's unsupported mixed-tile cast path entirely.
        tensors = tuple(ttnn.from_torch(torch.zeros(32 if kernel == bf16_column_sum and index >= count - outputs else rows,
                                                    32 if row_dot and index >= count - outputs else width,
                                                    dtype=torch.float32),
                                       dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                        for index in range(count))
        # The pinned TT-Lang private entry point separates compilation from
        # execution. Host-backed TTNN tensors avoid discovery/opening any device.
        kwargs = {'epsilon':0.000001} if kernel in (bf16_rms_forward,bf16_rms_backward) and width == 1280 else {}
        compiled = lower_fusion(kernel, tensors, outputs, **kwargs)
        assert compiled is not None
        assert compiled.num_pipe_sync_semaphores == 0
        assert compiled.pipe_sram_scratch_bytes == 0
        assert compiled.num_pipe_global_semaphores == 0
        descriptors = build_cb_descriptors(tensors, compiled.cb_configs, compiled.core_ranges)
        cb_bytes = sum(cb.total_size for cb in descriptors)
        assert cb_bytes <= 1336 * 1024
        files = []
        for index, item in enumerate(compiled.kernel_paths):
            source = Path(item[0])
            destination = output / f'{name}_{index}_{source.name}'
            shutil.copy2(source, destination)
            files.append(str(destination))
        results.append({'kernel': name, 'generated_sources': files,
                        'generated_source_sha256': [hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files],
                        'circular_buffer_bytes': cb_bytes, 'circular_buffer_count': len(descriptors)})
        program = {'name': name, 'shapes': [list(t.shape) for t in tensors],
                   'grid': [1, 1], 'kernels': [], 'cbs': []}
        if kwargs:
            program['epsilon'] = kwargs['epsilon']
        io_cbs = set()
        if dtype == ttnn.bfloat16:
            for path, thread in compiled.kernel_paths:
                if thread != 'compute':
                    io_cbs.update(int(value) for value in re.findall(r'CircularBuffer cb_ctarg_(\d+)\(', Path(path).read_text()))
            assert len(io_cbs) == count, (name, io_cbs)
            program['boundary_lowering'] = {'external_dtype': 'bfloat16', 'internal_dtype': 'float32',
                                              'io_cb_indices': sorted(io_cbs), 'tile_bytes': 2048}
            program['io_dtypes'] = ['bfloat16'] * count
        for index, ((_, thread), config, indices) in enumerate(zip(
                compiled.kernel_paths, compiled.kernel_configs, compiled.kernel_tensor_indices)):
            spec = {'path': str(Path(files[index]).resolve()), 'thread': thread,
                    'sha256': hashlib.sha256(Path(files[index]).read_bytes()).hexdigest(),
                    'tensor_indices': indices}
            if thread == 'compute':
                spec['config'] = {key: getattr(config, key) for key in [
                    'fp32_dest_acc_en', 'dst_full_sync_en', 'math_approx_mode', 'bfp8_pack_precise']}
                spec['config']['math_fidelity'] = config.math_fidelity.name
                spec['config']['unpack_to_dest_mode'] = [mode.name for mode in config.unpack_to_dest_mode]
            program['kernels'].append(spec)
        for descriptor in descriptors:
            fmt = descriptor.format_descriptors[0]
            cb = compiled.cb_configs[fmt.buffer_index]
            cb_dtype = cb.tensor.dtype if hasattr(cb, 'tensor') else format_name_to_ttnn_dtype(cb.data_format)
            boundary = fmt.buffer_index in io_cbs
            assert fmt.page_size == 4096
            program['cbs'].append({'total_size': descriptor.total_size // (2 if boundary else 1),
                'buffer_index': fmt.buffer_index, 'page_size': 2048 if boundary else fmt.page_size,
                'dtype': 'bfloat16' if boundary else str(cb_dtype).split('.')[-1].lower()})
        results[-1]['circular_buffer_bytes'] = sum(cb['total_size'] for cb in program['cbs'])
        (output / f'{name}.json').write_text(json.dumps(program, indent=2))
    (output / 'result.json').write_text(json.dumps({'npu_executions': 0,
        'tt_lang': importlib.metadata.version('tt-lang'), 'hidden': 1024,
        'l1_cb_budget_bytes': 1336 * 1024,
        'options': {'enable_fpu_binary_ops': False, 'strict_f32_acc': True,
                    'subblock_sync': True, 'maximize_dst': False},
        'scope': 'offline lowering, not SFPI binary compilation or hardware execution', 'kernels': results}, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
