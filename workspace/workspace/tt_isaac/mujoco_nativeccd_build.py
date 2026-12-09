"""Mechanically localize pinned C GJK/EPA storage/diagnostics for device RISC."""
from pathlib import Path
import re
import subprocess

from .storage import ROOT,write_json
from .decplm_parameter_world import digest

REVISION='1dc5bcb04a51dd1140a2b742353b3446698997f2'


def generate():
    def raw(name):return subprocess.check_output(['git','-C',str(ROOT/'mujoco'),'show',REVISION+':src/engine/'+name]).decode()
    source=raw('engine_collision_gjk.c');header=raw('engine_collision_gjk.h')
    definitions=header[header.index('// Status of an EPA run'):header.index('// run general convex collision detection')]
    target=ROOT/'tt_isaac/kernels';types=target/'mujoco_nativeccd_definitions.hpp'
    notice=header[:header.index('#ifndef')]
    types.write_text(notice+'#pragma once\n#include "mujoco_nativeccd_types.hpp"\nnamespace native_ccd {\n'+definitions+'}\n')
    body=source[source.index('#define mjMINVAL2'):]
    workspace='''
// Original TLS capacities, now explicit per-core workspace. Equations unchanged.
struct Workspace {
  Vertex vert_data[5+mjMAX_EPA_ITERATIONS];
  Face face_data[6*mjMAX_EPA_ITERATIONS];
  Face* map_data[6*mjMAX_EPA_ITERATIONS];
  int index_data[6+mjMAX_EPA_ITERATIONS],edge_data[6+mjMAX_EPA_ITERATIONS];
  mjCCDStatus status;
  mjModel model;mjData data;mjCCDObj objects[2];
  double sizes[6],position[6],rotation[18];
  int dataid[2],vertadr[2],vertnum[2],graphadr[2];
  uint32_t warnings;
};
'''
    body=body.replace('} Face;','} Face;\n'+workspace,1)
    signature='mjtNum mjc_ccd(const mjCCDConfig* config, mjCCDStatus* status, mjCCDObj* obj1, mjCCDObj* obj2)'
    if body.count(signature)!=1:raise ValueError('Pinned CCD entry signature changed')
    body=body.replace(signature,signature[:-1]+', Workspace* workspace)')
    replacements={
        'static _Thread_local Vertex vert_data[5 + mjMAX_EPA_ITERATIONS];':'Vertex* vert_data=workspace->vert_data;',
        'static _Thread_local Face face_data[6 * mjMAX_EPA_ITERATIONS];':'Face* face_data=workspace->face_data;',
        'static _Thread_local Face* map_data[6 * mjMAX_EPA_ITERATIONS];':'Face** map_data=workspace->map_data;',
        'static _Thread_local int index_data[6 + mjMAX_EPA_ITERATIONS];':'int* index_data=workspace->index_data;',
        'static _Thread_local int edge_data[6 + mjMAX_EPA_ITERATIONS];':'int* edge_data=workspace->edge_data;',
        'mju_warning("EPA: origin lies on affine hull of face");':'*obj1->warnings |= 1u;',
        'mju_warning("EPA: out of memory for faces on expanding polytope");':'*obj1->warnings |= 2u;',
        'status->epa_status = ret;':'status->epa_status = static_cast<mjEPAStatus>(ret);',
    }
    for before,after in replacements.items():
        if body.count(before)!=1:raise ValueError('Pinned storage/diagnostic declaration changed')
        body=body.replace(before,after)
    port=target/'mujoco_nativeccd_port.hpp'
    port.write_text(notice+'#pragma once\n#include "mujoco_nativeccd_definitions.hpp"\nnamespace native_ccd {\n'+body+'\n}\n')
    record=dict(revision=REVISION,original_core_sha256=__import__('hashlib').sha256(source.encode()).hexdigest(),
        scope='Original complete GJK/EPA control/math, entry ABI + five TLS aliases + two explicit warning flags only',
        replacements=replacements,outputs_sha256={str(p):digest(p) for p in (types,port)})
    write_json(ROOT/'outputs/tt_isaac/nativeccd-port-v1/portable-transform.json',record)
    return record


if __name__=='__main__':generate()
