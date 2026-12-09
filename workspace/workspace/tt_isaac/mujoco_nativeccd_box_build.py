"""Add the pinned original box support callback to the sealed native CCD core."""
import subprocess
from pathlib import Path
from .storage import ROOT,write_json
from .decplm_parameter_world import digest
from .mujoco_nativeccd_build import REVISION


def generate():
    root=ROOT/'tt_isaac/kernels';base=root/'mujoco_nativeccd_device_api.cpp'
    raw=subprocess.check_output(['git','-C',str(ROOT/'mujoco'),'show',REVISION+':src/engine/engine_collision_convex.c']).decode()
    start=raw.index('static void mjc_boxSupport(');stop=raw.index('// dot product between mjtNum and float',start)
    callback=raw[start:stop]
    text=base.read_text();marker='static void meshSupport('
    if text.count(marker)!=1:raise ValueError('Pinned support entry changed')
    text=text.replace(marker,callback+'\n'+marker,1)
    before='descriptor[i]!=mjGEOM_SPHERE && descriptor[i]!=mjGEOM_MESH'
    if text.count(before)!=1:raise ValueError('Pinned accepted-type branch changed')
    text=text.replace(before,before+' && descriptor[i]!=mjGEOM_BOX',1)
    before='obj.geom_type==mjGEOM_SPHERE?sphereSupport:(w.graphadr[i]>=0'
    if text.count(before)!=1:raise ValueError('Pinned support dispatch changed')
    text=text.replace(before,'obj.geom_type==mjGEOM_SPHERE?sphereSupport:obj.geom_type==mjGEOM_BOX?mjc_boxSupport:(w.graphadr[i]>=0',1)
    out=root/'mujoco_nativeccd_box_api.cpp';out.write_text(text)
    report=dict(passed=True,original_revision=REVISION,base_sha256=digest(base),generator_sha256=digest(__file__),
        box_callback_sha256=__import__('hashlib').sha256(callback.encode()).hexdigest(),output_sha256=digest(out),
        scope='Original verbatim box callback including corner IDs; only support dispatch/type acceptance extended; complete original GJK/EPA core unchanged')
    write_json(ROOT/'outputs/tt_isaac/nativeccd-port-v1/box-transform.json',report);return report


if __name__=='__main__':generate()
