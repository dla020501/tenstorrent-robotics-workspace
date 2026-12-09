"""Compile and physically verify FP32 implicit acceleration + FP64 integration."""
import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import numpy as np
from .storage import ROOT, DATA, read_json, write_json, now, device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_integrator import directory, checked as checked_reference


def sources():
    c = checked_reference()
    paths = [Path(__file__), ROOT / 'tt_isaac/mujoco_precision_runtime.py',
        ROOT / 'tt_isaac/kernels/mujoco_precision_integrator_reader.cpp', directory() / 'contract.json',
        directory() / 'acceleration/codegen/graph_0/main.py']
    return {**c['sources_sha256'], **{str(p): digest(p) for p in paths}}


def prepare():
    hashes = sources()
    folder = directory()
    if (folder / 'device-contract.json').exists():
        raise FileExistsError('Preserve integrator cross build')
    base = DATA / 'decplm/mujoco-adaptive/nativeccd-noc-v1/device-contract.json'
    c = read_json(base)
    command = c['kernels']['geometry']['command'].copy()
    command[command.index('-c') + 1] = str(ROOT / 'tt_isaac/kernels/mujoco_precision_integrator_reader.cpp')
    command[command.index('-o') + 1] = str(folder / 'integrator-bh.o')
    command[command.index('-MF') + 1] = str(folder / 'integrator-bh.d')
    # Six original row-major DRAM accessors, with actual per-row page widths.
    i = next(i for i, v in enumerate(command) if v.startswith('-DKERNEL_COMPILE_TIME_ARGS='))
    command[i] = '-DKERNEL_COMPILE_TIME_ARGS=2,256,2,896,2,512,2,256,2,256,2,32'
    result = subprocess.run(command, capture_output=True, text=True)
    (folder / 'compile.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError('Precision integrator real-header cross build failed')
    frames = []
    for line in (folder / 'integrator-bh.su').read_text().splitlines():
        name, amount, kind = line.split('\t')
        frames.append(dict(function=name, bytes=int(amount), kind=kind))
    total = sum(row['bytes'] for row in frames)
    if not 0 < total <= 6144 or any(row['kind'] != 'static' for row in frames):
        raise ValueError('Precision integrator stack budget exceeded')
    deps = shlex.split((folder / 'integrator-bh.d').read_text().replace('\\\n', ' ').split(':', 1)[1])
    report = dict(passed=True, sources_sha256=hashes, command=command, frames=frames, all_emitted_frame_sum_bytes=total,
        header_dependencies_sha256={p: digest(p) for p in deps}, compiler_sha256=digest(command[0]),
        outputs_sha256={name: digest(folder / name) for name in ('integrator-bh.o', 'integrator-bh.d', 'integrator-bh.su', 'compile.log')},
        native_verified=False, connected_physics_verified=False, task_success=False, checked_at=now())
    write_json(folder / 'device-contract.json', report)
    print('PRECISION_INTEGRATOR_COMPILED', total, flush=True)
    return report


def checked():
    folder = directory()
    c = read_json(folder / 'device-contract.json', {})
    if (not c.get('passed') or c.get('sources_sha256') != sources()
        or not closed(c.get('header_dependencies_sha256')) or c.get('compiler_sha256') != digest(c['command'][0])
        or not closed({str(folder / name): sha for name, sha in c.get('outputs_sha256', {}).items()})):
        raise ValueError('Current real-header precision integrator build required')
    return c


def native():
    checked()
    c = checked_reference()
    folder = directory()
    path = folder / 'native.json'
    if path.exists():
        raise FileExistsError('Preserve physical precision component attempt')
    os.environ['TT_VISIBLE_DEVICES'] = '0'
    report = dict(state='initializing', passed=False, cases=[], persistent_steps=[], pid=os.getpid(),
        contract_sha256=digest(folder / 'contract.json'), device_contract_sha256=digest(folder / 'device-contract.json'),
        sources_sha256=sources(), native_verified=False, physics_cpu_fallback=False,
        connected_physics_verified=False, task_success=False, started_at=now())
    device = None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            write_json(path, report)
            import torch, ttnn
            from .decplm_world import Program
            from .generated_runtime import device_only
            from .mujoco_precision_runtime import DeviceIntegrator
            torch.set_num_threads(1)
            sys.path.insert(0, str(DATA / 'decplm/pipeline/kinematics/graph_0'))
            import utils
            device = utils.DeviceGetter.get_device((1, 1), fabric_config=ttnn.FabricConfig.DISABLED)
            program = Program(folder / 'acceleration/codegen/graph_0', utils)
            def upload(value):
                return ttnn.from_torch(torch.from_numpy(np.asarray(value, dtype='float32').copy()),
                    dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
            with np.load(folder / 'metadata.npz') as a:
                joints = a['joints'].copy()
            integrator = None
            scalar, single, integer = (ctypes.POINTER(t) for t in (ctypes.c_double, ctypes.c_float, ctypes.c_int))
            port = ctypes.CDLL(str(folder / 'portable.so')).advance
            port.argtypes = [scalar, single, ctypes.c_int, integer]
            for case in c['cases']:
                with np.load(folder / case['file']) as a:
                    values = {key: a[key].copy() for key in a.files}
                if integrator is None:
                    integrator = DeviceIntegrator(device, utils, joints, values['initial'])
                else:
                    integrator.reset(values['initial'])
                inputs = [upload(values[str(i)]) for i in c['input_leaves']]
                with device_only(utils):
                    acceleration = program(inputs)[0]
                    outputs = integrator(acceleration)
                ttnn.synchronize_device(device)
                accel = ttnn.to_torch(acceleration).numpy().copy()
                raw = ttnn.to_torch(integrator.state).numpy().copy().view('float64').ravel()
                actual = {key: ttnn.to_torch(value).numpy().copy() for key, value in zip(('time', 'qpos', 'qvel'), outputs)}
                expected = values['initial'].copy()
                port(expected.ctypes.data_as(scalar), accel.ctypes.data_as(single), len(joints), joints.ctypes.data_as(integer))
                errors = dict(acceleration=float(abs(accel - values['acceleration']).max()), raw=float(abs(raw - expected).max()),
                    original_fp32_velocity=float(abs((values['initial'][57:111].astype('float32') + accel * np.float32(.005)) - values['expected_velocity']).max()))
                file = f"actual-{case['case']}.npz"
                np.savez(folder / file, acceleration=accel, raw=raw, expected=expected, **actual)
                row = dict(case=case['case'], errors=errors, file=file, output_sha256=digest(folder / file), passed=False)
                report['cases'].append(row)
                write_json(path, report)
                np.testing.assert_allclose(raw, expected, rtol=1e-12, atol=1e-12)
                for key, wanted in [('time', expected[111]), ('qpos', expected[:57]), ('qvel', expected[57:111])]:
                    np.testing.assert_array_equal(actual[key], np.asarray(wanted, dtype='float32'))
                if errors['original_fp32_velocity'] >= 1e-3:
                    raise AssertionError('Original implicit velocity bound exceeded')
                row['passed'] = True
                report['state'] = 'running'
                write_json(path, report)
                if case['case'] % 16 == 0:
                    print('PRECISION_INTEGRATOR_NATIVE', case['case'], errors, flush=True)
            # Stateful accumulation with the last actual implicit acceleration.
            # This is a numerical component probe, explicitly not a trajectory.
            initial = values['initial'].copy()
            integrator.reset(initial)
            expected = initial.copy()
            for index in range(64):
                with device_only(utils):
                    outputs = integrator(acceleration)
                ttnn.synchronize_device(device)
                raw = ttnn.to_torch(integrator.state).numpy().copy().view('float64').ravel()
                port(expected.ctypes.data_as(scalar), accel.ctypes.data_as(single), len(joints), joints.ctypes.data_as(integer))
                np.testing.assert_allclose(raw, expected, rtol=1e-12, atol=1e-12)
                name = f'persistent-{index}.npz'
                np.savez(folder / name, raw=raw, expected=expected)
                report['persistent_steps'].append(dict(index=index, passed=True, file=name, output_sha256=digest(folder / name)))
            report.update(state='checked', passed=True, native_verified=True, persistent_f64_accumulation_verified=True,
                graph_sha256=program.graph_sha256)
        except BaseException as error:
            report.update(state='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path, {**report, 'checked_at': now()})
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('prepare', 'native'))
    args = p.parse_args()
    {'prepare': prepare, 'native': native}[args.mode]()
