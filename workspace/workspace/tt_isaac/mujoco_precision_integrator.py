"""Original C position integration and velocity accumulation in device FP64.

Only integration precision changes. The implicit acceleration graph is a
mechanical prefix of the previously verified full FP32 implicit graph.
"""
import argparse
import ast
import ctypes
import os
from pathlib import Path
import subprocess
import numpy as np
from .storage import ROOT, DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

REVISION = '1dc5bcb04a51dd1140a2b742353b3446698997f2'
HEADER = ROOT / 'tt_isaac/kernels/mujoco_precision_integrator.hpp'


def directory():
    return DATA / 'decplm/mujoco-adaptive/precision-integrator-v1'


def function(text, name):
    import re
    match = re.search(r'^(?:void|mjtNum) ' + name + r'\(', text, re.M)
    if not match:
        raise ValueError('Pinned original function missing: ' + name)
    start, depth = text.index('{', match.start()), 1
    end = start + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[match.start():end]


def generate_header(folder):
    raw = {}
    for name in ('engine_util_blas.c', 'engine_util_spatial.c', 'engine_support.c'):
        raw[name] = subprocess.check_output(['git', '-C', str(ROOT / 'mujoco'), 'show',
            REVISION + ':src/engine/' + name]).decode()
        (folder / name).write_text(raw[name])
    notice = raw['engine_util_spatial.c'].split('#include', 1)[0]
    text = notice + '''#pragma once
#include <math.h>
namespace mujoco_precision {
using mjtNum = double;
constexpr double mjMINVAL=1e-15;
inline double mju_sqrt(double x){return sqrt(x);}
inline double mju_abs(double x){return fabs(x);}
inline double mju_sin(double x){return sin(x);}
inline double mju_cos(double x){return cos(x);}
inline void mju_copy3(double* a,const double* b){for(int i=0;i<3;i++)a[i]=b[i];}
'''
    for name in ('mju_normalize3', 'mju_normalize4'):
        text += 'inline ' + function(raw['engine_util_blas.c'], name) + '\n'
    for name in ('mju_mulQuat', 'mju_axisAngle2Quat', 'mju_quatIntegrate'):
        text += 'inline ' + function(raw['engine_util_spatial.c'], name) + '\n'
    # Direct original joint loop, with the three immutable model arrays supplied
    # as metadata rather than a pointer to the CPU model structure.
    code = function(raw['engine_support.c'], 'mj_integratePos')
    code = code.replace('void mj_integratePos(const mjModel* m, mjtNum* qpos, const mjtNum* qvel, mjtNum dt)',
        'inline void integrate_pos(int njnt,const int* joints,mjtNum* qpos,const mjtNum* qvel,mjtNum dt)')
    substitutions = {'m->njnt': 'njnt', 'm->jnt_qposadr[j]': 'joints[j*3+1]',
        'm->jnt_dofadr[j]': 'joints[j*3+2]', 'm->jnt_type[j]': 'joints[j*3]',
        '(mjtJoint) ': '', 'mjJNT_FREE': '0', 'mjJNT_BALL': '1', 'mjJNT_SLIDE': '2',
        'mjJNT_HINGE': '3', 'mjFALLTHROUGH;': '[[fallthrough]];'}
    for before, after in substitutions.items():
        code = code.replace(before, after)
    text += code + '''
inline void advance(double* state,const float* acceleration,int njnt,const int* joints) {
  constexpr double dt=0.005;
  double* qpos=state;double* qvel=state+57;
  for(int i=0;i<54;i++)qvel[i]+=double(acceleration[i])*dt;
  integrate_pos(njnt,joints,qpos,qvel,dt);
  state[111]+=dt;
}
}
'''
    if HEADER.exists():
        raise FileExistsError('Preserve precision integrator port')
    HEADER.write_text(text)
    wrapper = folder / 'portable.cpp'
    wrapper.write_text('#include "mujoco_precision_integrator.hpp"\n'
        'extern "C" void advance(double* s,const float* a,int n,const int* j){mujoco_precision::advance(s,a,n,j);}\n')
    subprocess.run(['g++', '-std=c++17', '-O2', '-ffp-contract=off', '-fPIC', '-shared',
        '-I' + str(HEADER.parent), str(wrapper), '-o', str(folder / 'portable.so')], check=True)


def acceleration_prefix(folder):
    source = DATA / 'decplm/implicit/flat2d/codegen/graph_0'
    native = read_json(source.parent.parent / 'native.json')
    if not native.get('passed') or native.get('graph_sha256') != digest(source / 'main.py'):
        raise ValueError('Previously verified implicit graph required')
    tree = ast.parse((source / 'main.py').read_text())
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_main')
    assignments = {node.targets[0].id: (i, node.value) for i, node in enumerate(fn.body)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
    output = fn.body[-1]
    if not isinstance(output, ast.Return) or not isinstance(output.value, ast.List) or len(output.value.elts) != 3:
        raise ValueError('Original implicit output schema changed')
    velocity = output.value.elts[2].id
    addition = assignments[velocity][1]
    if not isinstance(addition, ast.Call) or addition.func.attr != 'add':
        raise ValueError('Original velocity accumulation changed')
    increment = assignments[addition.args[1].id][1]
    if not isinstance(increment, ast.Call) or increment.func.attr != 'multiply':
        raise ValueError('Original timestep multiply changed')
    acceleration = increment.args[0].id
    # The timestep binding is fixed and tested against original implicit CPU
    # fixtures. No subtract/divide of a rounded velocity reconstructs it.
    if increment.args[1].id != 'var_38' or acceleration != 'ttnn_concat_107':
        raise ValueError('Pinned implicit acceleration prefix changed; re-audit required')
    position = assignments[acceleration][0]
    fn.body = fn.body[:position + 1] + [ast.Return(value=ast.List(elts=[ast.Name(id=acceleration, ctx=ast.Load())], ctx=ast.Load()))]
    ast.fix_missing_locations(tree)
    target = folder / 'acceleration/codegen/graph_0'
    target.mkdir(parents=True)
    (target / 'main.py').write_text(ast.unparse(tree) + '\n')
    for item in source.iterdir():
        if item.name not in ('main.py', '__pycache__'):
            (target / item.name).symlink_to(item)
    return dict(source_sha256=digest(source / 'main.py'), graph_sha256=digest(target / 'main.py'),
        source=str(source / 'main.py'), acceleration_variable=acceleration,
        transformation='Unchanged original function prefix through implicit acceleration; return that tensor before timestep multiply or velocity/position rounding')


def sources():
    folder = directory()
    original = DATA / 'decplm/implicit/flat2d'
    paths = [Path(__file__), HEADER, ROOT / 'tt_isaac/generated_runtime.py', ROOT / 'tt_isaac/decplm_world.py',
        DATA / 'decplm/scene-mjx.mjb', DATA / 'decplm/runtime/schema.json',
        ROOT / '.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2',
        *[original / name for name in ('contract.json', 'native.json', 'codegen/graph_0/main.py')],
        *[folder / name for name in ('engine_util_blas.c', 'engine_util_spatial.c', 'engine_support.c', 'portable.cpp', 'portable.so')]]
    paths += list((original / 'codegen/graph_0/tensors').glob('*'))
    return {str(p): digest(p) for p in paths if p.is_file()}


def prepare():
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import derivative, support, forward
    if mujoco.__version__ != '3.3.2':
        raise ValueError('Pinned original C required')
    folder = directory()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'contract.json').exists():
        raise FileExistsError('Preserve precision integrator component')
    generate_header(folder)
    transformation = acceleration_prefix(folder)
    m = mujoco.MjModel.from_binary_path(str(DATA / 'decplm/scene-mjx.mjb'))
    if (m.nq, m.nv, m.nu, m.opt.timestep, m.na) != (57, 54, 36, .005, 0):
        raise ValueError('Complete original model and timestep required')
    joints = np.stack((m.jnt_type, m.jnt_qposadr, m.jnt_dofadr), axis=1).astype('int32')
    np.savez(folder / 'metadata.npz', joints=joints)
    model = mjx.put_model(m)
    contract = read_json(DATA / 'decplm/implicit/flat2d/contract.json')
    schema = read_json(DATA / 'decplm/runtime/schema.json')
    cdata = mujoco.MjData(m)
    template = mjx.put_data(m, cdata)
    leaves, tree = jax.tree_util.tree_flatten(template)
    live = contract['input_leaves']
    def accel(*values):
        current = list(leaves)
        for index, value in zip(live, values):
            current[index] = value
        state = jax.tree_util.tree_unflatten(tree, current)
        qderiv = derivative.deriv_smooth_vel(model, state)
        mass = support.full_m(model, state) if support.is_sparse(model) else state.qM
        effective = mass - model.opt.timestep * qderiv
        return jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(effective), state.qfrc_smooth + state.qfrc_constraint)
    compiled = jax.jit(accel, backend='cpu')
    scalar, single, integer = (ctypes.POINTER(t) for t in (ctypes.c_double, ctypes.c_float, ctypes.c_int))
    port = ctypes.CDLL(str(folder / 'portable.so')).advance
    port.argtypes = [scalar, single, ctypes.c_int, integer]
    recorded, cases = {}, []
    profile = DATA / 'decplm/mujoco-adaptive/cad-connected-v3'
    source = profile / 'continuation-0.npz'
    with np.load(source) as a:
        control = a['initial_ctrl'].copy()
    recorded[str(source)] = digest(source)
    samples = []
    for step in range(56):
        file = profile / f'continuation-0-{step:03d}.npz'
        with np.load(file) as a:
            samples.append((file, a['qpos'].copy(), a['qvel'].copy(), control.copy()))
    for seed in range(4):
        file = profile / f'continuation-{seed}.npz'
        with np.load(file) as a:
            for index in (0, 8, 16, 24, 32, 48, 55, 63):
                samples.append((file, a['qpos'][index].astype('float32'), a['qvel'][index].astype('float32'), a['initial_ctrl'].copy()))
    for index, (file, qpos, qvel, ctrl) in enumerate(samples):
        recorded[str(file)] = digest(file)
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:], d.ctrl[:] = qpos, qvel, ctrl
        mujoco.mj_forward(m, d)
        raw = mjx.put_data(m, d)
        values, _ = jax.tree_util.tree_flatten(raw)
        inputs = [values[i] for i in live]
        acceleration = np.asarray(compiled(*inputs))
        expected = forward.implicit(model, raw)
        velocity = np.asarray(raw.qvel) + acceleration * np.float32(.005)
        np.testing.assert_allclose(velocity, expected.qvel, rtol=1e-6, atol=1e-6)
        initial = np.r_[qpos.astype('float64'), qvel.astype('float64'), 0.]
        result = initial.copy()
        port(result.ctypes.data_as(scalar), acceleration.ctypes.data_as(single), m.njnt, joints.ctypes.data_as(integer))
        oracle = initial.copy()
        oracle[57:111] += acceleration.astype('float64') * .005
        mujoco.mj_integratePos(m, oracle[:57], oracle[57:111], .005)
        oracle[111] += .005
        np.testing.assert_allclose(result, oracle, rtol=1e-14, atol=1e-14)
        np.savez(folder / f'case-{index}.npz', **{str(i): np.asarray(value) for i, value in zip(live, inputs)},
            initial=initial, acceleration=acceleration, expected=oracle, expected_velocity=velocity)
        cases.append(dict(case=index, file=f'case-{index}.npz', passed=True, port_error=float(abs(result-oracle).max())))
        if index % 16 == 0:
            print('PRECISION_INTEGRATOR_CPU', index, flush=True)
    c = dict(passed=True, cases=cases, input_leaves=live, timestep=.005, njnt=m.njnt, state_doubles=112,
        sources_sha256=sources(), recorded_sources_sha256=recorded,
        files_sha256={p.name: digest(p) for p in folder.glob('*.npz')}, transformation=transformation,
        cpu_f64_port_verified=True, native_verified=False, connected_physics_verified=False, task_success=False,
        scope='88 original full-model states: unchanged FP32 implicit acceleration plus pinned C FP64 state integration; component preparation, not a trajectory pass', checked_at=now())
    write_json(folder / 'contract.json', c)
    print('PRECISION_INTEGRATOR_PREPARED', len(cases), flush=True)
    return c


def checked():
    folder = directory()
    c = read_json(folder / 'contract.json', {})
    if (not c.get('passed') or len(c.get('cases', [])) != 88 or c.get('sources_sha256') != sources()
        or not closed(c.get('recorded_sources_sha256'))
        or not closed({str(folder / name): sha for name, sha in c.get('files_sha256', {}).items()})
        or c['transformation']['graph_sha256'] != digest(folder / 'acceleration/codegen/graph_0/main.py')):
        raise ValueError('Current complete CPU precision-integrator evidence required')
    return c


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('prepare',))
    args = p.parse_args()
    prepare()
