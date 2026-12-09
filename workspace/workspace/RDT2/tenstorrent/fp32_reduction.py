"""Native FP32 reduction lowering for the pinned TT-Lang fusion kernels.

The installed compiler emits FPU reductions whose source format is TF32.
Replace their reduction regions with SFPU FP32 sums, retaining the existing
CB handshakes and output locations. This is intentionally limited to the
observed SUM row/column patterns; an unfamiliar form fails instead of being
silently rewritten.
"""
import re


def native_fp32_sums(source):
    lines = source.splitlines()
    result = []
    cb_indices = set()
    row_count = 0
    col_count = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        indent = line[:len(line) - len(line.lstrip())]
        if 'PACK((llk_pack_reconfig_l1_acc(' in line and i + 1 < len(lines) and 'for (size_t' in lines[i + 1]:
            depth = 0
            end = i + 1
            for end in range(i + 1, len(lines)):
                depth += lines[end].count('{') - lines[end].count('}')
                if depth == 0:
                    break
            block = '\n'.join(lines[i:end + 1])
            if 'ReduceDim::REDUCE_ROW' in block:
                assert 'llk_pack_reconfig_l1_acc' in lines[end + 1]
                match = re.search(r'for \(size_t (\w+) = (\w+); \1 < (\w+); \1 \+= (\w+)\)', block)
                tile, first, count, step = match.groups()
                match = re.search(r'reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, false>\(get_compile_time_arg_val\((\d+)\), get_compile_time_arg_val\((\d+)\), get_compile_time_arg_val\((\d+)\)\)', block)
                assert match is not None
                input_cb, _, output_cb = match.groups()
                cb_indices.add(int(input_cb))
                result.extend(indent + s for s in [
                    'PACK((llk_pack_reconfig_l1_acc(false)));',
                    'tile_regs_acquire();',
                    f'copy_tile_init(get_compile_time_arg_val({input_cb}));',
                    f'copy_tile(get_compile_time_arg_val({input_cb}), {first}, 0);',
                    f'for (size_t {tile} = {first} + {step}; {tile} < {count}; {tile} += {step}) {{',
                    f'  copy_tile_init(get_compile_time_arg_val({input_cb}));',
                    f'  copy_tile(get_compile_time_arg_val({input_cb}), {tile}, 1);',
                    '  add_binary_tile_init();',
                    '  add_binary_tile(0, 1, 0);',
                    '}',
                    'sfpu_reduce_init<PoolType::SUM, DataFormat::Float32, true>();',
                    'sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW, true>(0);',
                    'tile_regs_commit();', 'tile_regs_wait();',
                    f'pack_tile<true>(0, get_compile_time_arg_val({output_cb}), 0);',
                    'tile_regs_release();'])
                row_count += 1
                i = end + 2
                continue
        single = re.search(r'reduce_init<PoolType::SUM, ReduceDim::REDUCE_(ROW|COL), (true|false)>', line)
        if single:
            axis, fp32 = single.groups()
            match = re.search(r'get_compile_time_arg_val\((\d+)\), get_compile_time_arg_val\((\d+)\), get_compile_time_arg_val\((\d+)\)', line)
            assert match is not None
            input_cb, _, output_cb = match.groups()
            tile_match = re.search(r', (\w+), (\w+), (\w+)\);$', lines[i + 1])
            assert f'reduce_tile<PoolType::SUM, ReduceDim::REDUCE_{axis}, {fp32}>' in lines[i + 1]
            assert lines[i + 2].strip() == 'reduce_uninit();'
            tile, _, destination = tile_match.groups()
            cb_indices.add(int(input_cb))
            result.extend(indent + s for s in [
                f'copy_tile_init(get_compile_time_arg_val({input_cb}));',
                f'copy_tile(get_compile_time_arg_val({input_cb}), {tile}, {destination});',
                'sfpu_reduce_init<PoolType::SUM, DataFormat::Float32, true>();',
                f'sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_{axis}, true>({destination});'])
            row_count += int(axis == 'ROW')
            col_count += int(axis == 'COL')
            i += 3
            continue
        result.append(line)
        i += 1
    assert row_count + col_count == len(re.findall(r'(?<!sfpu_)reduce_init<PoolType::SUM', source))
    rewritten = '\n'.join(result) + '\n'
    assert re.search(r'(?<!sfpu_)reduce_init<PoolType::SUM', rewritten) is None
    rewritten = '#include "api/compute/compute_kernel_api.h"\n' + rewritten
    return rewritten, cb_indices, {'row_reductions': row_count, 'column_reductions': col_count}
