"""Original C54-body forward kinematics on the private FP64 position state."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import numpy as np
from .storage import ROOT, DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_integrator import REVISION, function

HEADER = ROOT / 'tt_isaac/kernels/mujoco_precision_kinematics.hpp'
REAL_FIELDS = ('body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'jnt_pos', 'jnt_axis',
               'qpos0', 'geom_pos', 'geom_quat', 'site_pos', 'site_quat')
INT_FIELDS = ('body_parentid', 'body_jntadr', 'body_jntnum', 'body_mocapid', 'body_sameframe',
              'jnt_type', 'jnt_qposadr', 'geom_bodyid', 'geom_sameframe', 'site_bodyid', 'site_sameframe')
OUTPUTS = [('qpos', (57,)), ('xpos', (54, 3)), ('xquat', (54, 4)), ('xmat', (54, 3, 3)),
           ('xipos', (54, 3)), ('ximat', (54, 3, 3)), ('xanchor', (39, 3)), ('xaxis', (39, 3)),
           ('geom_xpos', (118, 3)), ('geom_xmat', (118, 3, 3)), ('site_xpos', (2, 3)), ('site_xmat', (2, 3, 3))]


def directory():
    return DATA / 'decplm/mujoco-adaptive/precision-kinematics-v1'


def generate(model, folder):
    raw = {}
    for name in ('engine_core_smooth.c', 'engine_util_blas.c', 'engine_util_spatial.c', 'engine_support.c'):
        raw[name] = subprocess.check_output(['git', '-C', str(ROOT / 'mujoco'), 'show', REVISION + ':src/engine/' + name]).decode()
        (folder / name).write_text(raw[name])
    real, integer, fields = [], [], {}
    for names, storage, dtype in ((REAL_FIELDS, real, 'float64'), (INT_FIELDS, integer, 'int32')):
        for name in names:
            array = np.asarray(getattr(model, name), dtype=dtype).ravel()
            fields[name] = dict(offset=sum(len(x) for x in storage), size=len(array), dtype=dtype)
            storage.append(array)
    real = np.concatenate(real)
    integer = np.concatenate(integer)
    if real.size > 2048 or integer.size > 1024:
        raise ValueError('Complete original model must fit declared metadata pages')
    packed_real = np.zeros(2048, dtype='float64'); packed_real[:real.size] = real
    packed_int = np.zeros(1024, dtype='int32'); packed_int[:integer.size] = integer
    offsets, cursor = {}, 0
    for name, shape in OUTPUTS:
        offsets[name] = cursor; cursor += int(np.prod(shape))
    padded = (cursor + 3) // 4 * 4
    if padded * 8 > 32768:
        raise ValueError('Complete original kinematic workspace exceeds32KiB')
    notice = raw['engine_core_smooth.c'].split('#include', 1)[0]
    text = notice + '''#pragma once
#include <string.h>
#include "mujoco_precision_integrator.hpp"
namespace mujoco_precision_fk {
using namespace mujoco_precision;
using mjtByte=unsigned char;
using mjtJoint=int;
using mjtSameFrame=int;
constexpr int mjJNT_FREE=0,mjJNT_BALL=1,mjJNT_SLIDE=2,mjJNT_HINGE=3;
constexpr int mjSAMEFRAME_NONE=0,mjSAMEFRAME_BODY=1,mjSAMEFRAME_INERTIA=2,mjSAMEFRAME_BODYROT=3,mjSAMEFRAME_INERTIAROT=4;
struct mjModel {int nbody=54,nsite=2,ngeom=118;
'''
    text += ''.join('double* ' + name + ';\n' for name in REAL_FIELDS)
    text += ''.join('int* ' + name + ';\n' for name in INT_FIELDS) + '};\nstruct mjData {int error=0;\n'
    text += ''.join('double* ' + name + ';\n' for name, _ in OUTPUTS)
    text += 'double* mocap_pos=nullptr;double* mocap_quat=nullptr;};\n'
    # Preserve original vector helper equations, including specialized quaternion
    # zero/identity branches and original normalization already in the integrator.
    for name in ('mju_zero', 'mju_zero3', 'mju_unit4', 'mju_copy', 'mju_copy3', 'mju_copy4',
                 'mju_dot3', 'mju_addTo3', 'mju_addToScl3', 'mju_sub3', 'mju_mulMatVec3'):
        text += 'inline ' + function(raw['engine_util_blas.c'], name) + '\n'
    for name in ('mju_rotVecQuat', 'mju_quat2Mat'):
        text += 'inline ' + function(raw['engine_util_spatial.c'], name) + '\n'
    text += 'inline ' + function(raw['engine_support.c'], 'mj_local2Global') + '\n'
    code = function(raw['engine_core_smooth.c'], 'mj_kinematics')
    code = code.replace('mjERROR("unknown joint type %d", jtype);', 'd->error=1;return;')
    text += 'inline ' + code + '\n'
    text += 'inline void bind(mjModel& m,mjData& d,double* real,int* integer,double* out){\n'
    for name in REAL_FIELDS:
        text += f'm.{name}=real+{fields[name]["offset"]};\n'
    for name in INT_FIELDS:
        text += f'm.{name}=integer+{fields[name]["offset"]};\n'
    for name, _ in OUTPUTS:
        text += f'd.{name}=out+{offsets[name]};\n'
    text += '}\n' + f'constexpr int WORK_DOUBLES={cursor},PADDED_DOUBLES={padded};\n' + '}\n'
    if HEADER.exists():
        raise FileExistsError('Preserve original C kinematic port')
    HEADER.write_text(text)
    wrapper = folder / 'portable.cpp'
    wrapper.write_text('#include "mujoco_precision_kinematics.hpp"\n'
        'extern "C" int fk(double* r,int* i,const double* qp,double* out){'
        'mujoco_precision_fk::mjModel m;mujoco_precision_fk::mjData d;'
        'mujoco_precision_fk::bind(m,d,r,i,out);'
        'for(int k=0;k<57;k++)d.qpos[k]=qp[k];'
        'mujoco_precision_fk::mj_kinematics(&m,&d);return d.error;}\n')
    result = subprocess.run(['g++', '-std=c++17', '-O2', '-ffp-contract=off', '-fPIC', '-shared',
        '-I' + str(HEADER.parent), str(wrapper), '-o', str(folder / 'portable.so')], capture_output=True, text=True)
    (folder / 'compile.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError('Original kinematic host port did not compile')
    np.savez(folder / 'metadata.npz', real=packed_real, integer=packed_int)
    return dict(fields=fields, outputs=[dict(name=name, shape=list(shape), offset=offsets[name]) for name, shape in OUTPUTS],
        work_doubles=cursor, padded_doubles=padded, metadata_real_doubles=2048, metadata_int_words=1024)


def sources():
    folder = directory()
    paths = [Path(__file__), HEADER, ROOT / 'tt_isaac/kernels/mujoco_precision_integrator.hpp',
        ROOT / 'tt_isaac/mujoco_precision_integrator.py', DATA / 'decplm/scene-mjx.mjb',
        ROOT / '.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2',
        *[folder / name for name in ('engine_core_smooth.c', 'engine_util_blas.c', 'engine_util_spatial.c', 'engine_support.c', 'portable.cpp', 'portable.so')]]
    return {str(p): digest(p) for p in paths}


def prepare():
    import mujoco
    if mujoco.__version__ != '3.3.2':
        raise ValueError('Pinned original C required')
    folder = directory(); folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'contract.json').exists():
        raise FileExistsError('Preserve forward kinematics reference')
    m = mujoco.MjModel.from_binary_path(str(DATA / 'decplm/scene-mjx.mjb'))
    if (m.nbody, m.njnt, m.ngeom, m.nsite, m.nmocap, m.nflex) != (54, 39, 118, 2, 0, 0):
        raise ValueError('Complete original scene required')
    if not np.all(m.body_mocapid == -1) or not np.all(np.isin(m.jnt_type, (0, 3))):
        raise ValueError('Unsupported model features must not enter the exact port')
    layout = generate(m, folder)
    with np.load(folder / 'metadata.npz') as a:
        real, integer = a['real'].copy(), a['integer'].copy()
    scalar, ints = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    port = ctypes.CDLL(str(folder / 'portable.so')).fk
    port.argtypes = [scalar, ints, scalar, scalar]; port.restype = ctypes.c_int
    samples, recorded = [], {}
    component = folder.parent / 'precision-integrator-v1'
    for index in range(88):
        file = component / f'case-{index}.npz'
        with np.load(file) as a:
            samples.append((file, 'actual-implicit-component', a['initial'][:57].copy()))
    run = folder.parent / 'cad-connected-v4'
    for seed in range(3):
        for index in (*range(0, 64, 8),):
            file = run / f'continuation-{seed}-{index:03d}.npz'
            with np.load(file) as a:
                samples.append((file, 'actual-private-f64', a['private_f64_state'][:57].copy()))
    file = run / 'continuation-2-063.npz'
    with np.load(file) as a:
        samples.append((file, 'actual-private-f64-failure', a['private_f64_state'][:57].copy()))
    for seed in range(4):
        file = run / f'continuation-{seed}.npz'
        with np.load(file) as a:
            for index in (0, 8, 16, 24, 32, 48, 55, 63):
                samples.append((file, 'independent-c-continuation', a['qpos'][index].copy()))
    cases = []
    for index, (file, kind, qpos) in enumerate(samples):
        recorded[str(file)] = digest(file)
        data = mujoco.MjData(m); data.qpos[:] = qpos
        mujoco.mj_kinematics(m, data)
        expected = np.concatenate([getattr(data, name).ravel() for name, _ in OUTPUTS])
        actual = np.zeros(layout['padded_doubles'])
        result = port(real.ctypes.data_as(scalar), integer.ctypes.data_as(ints), qpos.ctypes.data_as(scalar), actual.ctypes.data_as(scalar))
        if result:
            raise ValueError('Original kinematic port reported an error')
        np.testing.assert_allclose(actual[:len(expected)], expected, rtol=1e-13, atol=1e-13)
        name = f'case-{index}.npz'; np.savez(folder / name, qpos=qpos, expected=expected, actual=actual)
        cases.append(dict(case=index, kind=kind, file=name, passed=True, maximum_error=float(abs(actual[:len(expected)]-expected).max())))
    if len(cases) != 145:
        raise ValueError('Complete actual/continued145-input kinematic proof required')
    c = dict(passed=True, cases=cases, layout=layout, sources_sha256=sources(), recorded_sources_sha256=recorded,
        files_sha256={p.name: digest(p) for p in folder.glob('*.npz')}, native_verified=False,
        connected_physics_verified=False, task_success=False,
        scope='Original54body/39joint/118geom/2site kinematics from FP64 positions; CPU port versus unmodified C, not native or dynamics credit', checked_at=now())
    write_json(folder / 'contract.json', c)
    print('PRECISION_KINEMATICS_CPU', len(cases), max(row['maximum_error'] for row in cases), layout['padded_doubles'], flush=True)
    return c


def checked():
    c = read_json(directory() / 'contract.json', {})
    if (not c.get('passed') or len(c.get('cases', [])) != 145 or c.get('sources_sha256') != sources()
        or not closed(c.get('recorded_sources_sha256'))
        or not closed({str(directory() / name): sha for name, sha in c.get('files_sha256', {}).items()})):
        raise ValueError('Complete current original-C kinematic reference required')
    return c


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=('prepare',)); p.parse_args(); prepare()
