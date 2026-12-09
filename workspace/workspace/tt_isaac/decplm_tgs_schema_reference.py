"""Compare preserved official schema declarations with the native prototype.

Documentation is reference evidence, not an installed Kit parser query. The
payload's unauthored properties cannot be equated to the robot's overrides.
"""
from html.parser import HTMLParser
from pathlib import Path
import re

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


class Text(HTMLParser):
    def __init__(self):super().__init__();self.parts=[]
    def handle_data(self,data):self.parts.append(data)


def run():
    from pxr import Usd,UsdPhysics
    root=DATA/'decplm';directory=root/'tgs-source-bindings';snapshots=directory/'upstream-schema'
    declarations={};sources={}
    for name,prefix,fields in (
        ('rigid_body','physxRigidBody',('solverPositionIterationCount','solverVelocityIterationCount','angularDamping','maxDepenetrationVelocity','cfmScale','contactSlopCoefficient')),
        ('collision','physxCollision',('contactOffset','restOffset'))):
        path=snapshots/(name+'.html');parser=Text();parser.feed(path.read_text())
        text=' '.join(' '.join(parser.parts).split())
        values={}
        for field in fields:
            match=re.search(re.escape(prefix+':'+field)+r'\s*=\s*(-?(?:inf|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?))',text)
            if not match:raise ValueError('Official schema declaration missing: '+field)
            number=match.group(1);values[field]=number if 'inf' in number else float(number)
        declarations[prefix]=values
        sources[name]=dict(url='https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_'+name+'_a_p_i.html',
            snapshot=str(path),sha256=digest(path),generated=re.search(r'Generated on (.*?) by',text).group(1))
    cube_path=ROOT/'Decentralized-Pinch-Lift-Move/drail_extensions/drail_extensions/research_bikram/assets/usds/cube/cube.usda'
    cube=Usd.Stage.Open(str(cube_path));bodies=[p for p in cube.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    fields=('solverPositionIterationCount','solverVelocityIterationCount','angularDamping','maxDepenetrationVelocity')
    authored=[dict(path=str(p.GetPath()),attributes={name:p.GetAttribute('physxRigidBody:'+name).HasAuthoredValueOpinion() for name in fields}) for p in bodies]
    if len(bodies)!=1 or any(any(row['attributes'].values()) for row in authored):
        raise ValueError('Original payload no longer inherits the documented rigid-body defaults')
    native=read_json(root/'tgs-island/connected/native.json',{})
    runtime=native['runtime']['tgs_runtime'];steps=runtime['physical_steps']
    position=runtime['position_substeps']//steps
    additional_joint_sweeps=(runtime['program_calls']['joint']-runtime['position_substeps'])//steps
    body_defaults=declarations['physxRigidBody']
    report=dict(state='checked',checked_at=now(),documentation_extracted=True,sources=sources,
        source_schema_defaults=declarations,payload_authored_attributes=authored,payload_usd_sha256=digest(cube_path),
        native_record_sha256=digest(root/'tgs-island/connected/native.json'),
        native_position_substeps_per_frame=position,native_additional_joint_sweeps_per_frame=additional_joint_sweeps,
        documented_payload_position_iterations=int(body_defaults['solverPositionIterationCount']),
        documented_payload_velocity_iterations=int(body_defaults['solverVelocityIterationCount']),
        documented_schema_iteration_gap_identified=position<int(body_defaults['solverPositionIterationCount']) or additional_joint_sweeps<int(body_defaults['solverVelocityIterationCount']),
        actual_installed_kit_schema_version_verified=False,actual_kit_parameter_binding_verified=False,
        full_original_isaac_profile_verified=False,
        scope='Preserved official schema documentation plus actual original USD authoring and actual native counters; installed Kit version/parser remains unqueried',
        remaining=['Resolve inherited payload solver iteration settings in the target Kit/schema version and implement appropriate body/island iteration scheduling',
            'Resolve inherited payload damping and depenetration caps; SDK core defaults alone do not prove USD parser behavior',
            'Resolve automatic contact offsets when the collision schema declaration is -inf'])
    write_json(directory/'documented-defaults.json',report)
    return report


if __name__=='__main__':
    result=run();print({key:result[key] for key in ('native_position_substeps_per_frame','documented_payload_position_iterations','documented_payload_velocity_iterations','documented_schema_iteration_gap_identified')})
