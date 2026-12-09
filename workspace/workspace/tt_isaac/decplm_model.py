"""Export the existing decPLM model, including an audited MJX shape adapter."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

from .storage import DATA, ROOT, now, write_json


def export(segments=64):
    project=ROOT/'Decentralized-Pinch-Lift-Move'
    sys.path.insert(0,str(project))
    import mujoco
    from decplm_mujoco.env import MuJoCoVectorEnv,build_scene
    from decplm_mujoco.policy import load_policy,load_locomotion
    env=MuJoCoVectorEnv(low_noise=False,command=(0,0,0,.2))
    directory=DATA/'decplm';directory.mkdir(parents=True,exist_ok=True)
    try:
        source=build_scene()
        (directory/'scene.xml').write_text(source)
        mujoco.mj_saveModel(env.model,str(directory/'scene.mjb'),None)
        np.savez(directory/'initial.npz',qpos=env.data[0].qpos,qvel=env.data[0].qvel,ctrl=env.data[0].ctrl)
        root=ET.fromstring(source);assets=root.find('asset')
        changes=[];cache={}
        for geom in root.iter('geom'):
            if geom.get('type')!='cylinder' or geom.get('contype','1')=='0':continue
            radius,halfheight=map(float,geom.get('size').split())
            key=(radius,halfheight)
            if key not in cache:
                name=f'mjx_cylinder_{len(cache)}';cache[key]=name
                # Inscribed convex polygon: analytical radial error is bounded.
                theta=np.arange(segments)*2*np.pi/segments
                vertices=np.array([[radius*np.cos(t),radius*np.sin(t),z]
                                   for z in (-halfheight,halfheight) for t in theta])
                ET.SubElement(assets,'mesh',name=name,vertex=' '.join(f'{x:.12g}' for x in vertices.flat))
            changes.append({'geom':geom.get('name'),'from':'cylinder','to':'convex mesh',
                            'radius':radius,'half_height':halfheight,'segments':segments,
                            'max_radial_error_m':radius*(1-np.cos(np.pi/segments))})
            geom.set('type','mesh');geom.set('mesh',cache[key]);geom.attrib.pop('size',None)
        xml=ET.tostring(root,encoding='unicode')
        (directory/'scene-mjx.xml').write_text(xml)
        candidate=mujoco.MjModel.from_xml_string(xml)
        mujoco.mj_saveModel(candidate,str(directory/'scene-mjx.mjb'),None)
        for field in ('nq','nv','nbody','nu','ngeom'):
            assert getattr(candidate,field)==getattr(env.model,field)
        for field in ('body_mass','body_inertia','body_ipos','jnt_axis','jnt_pos','jnt_range',
                      'actuator_gainprm','actuator_biasprm','geom_friction','geom_contype','geom_conaffinity'):
            assert np.array_equal(getattr(candidate,field),getattr(env.model,field)),field
        weights={}
        for prefix,network in [('high',load_policy().actor),('low',load_locomotion())]:
            for key,value in network.state_dict().items():weights[prefix+'.'+key]=value.detach().numpy()
        np.savez(directory/'policy-weights.npz',**weights)
        report={'passed':True,'checked_at':now(),'source_project':str(project),
                'nq':candidate.nq,'nv':candidate.nv,'nbody':candidate.nbody,'nu':candidate.nu,
                'ngeom':candidate.ngeom,'source_xml_sha256':hashlib.sha256(source.encode()).hexdigest(),
                'adapted_xml_sha256':hashlib.sha256(xml.encode()).hexdigest(),
                'unchanged':['body mass/inertia/COM','joint axes/frames/limits','actuators',
                             'friction','collision filtering','feet spheres','pad boxes','payload box'],
                'changes':changes,'max_surface_error_m':max(c['max_radial_error_m'] for c in changes),
                'reason':'MJX lacks cylinder/box and cylinder/mesh collision functions; preserve all pairs with bounded convex surface approximation.',
                'task_success':False,'isaac_kit_running':False}
        write_json(directory/'model-adapter.json',report)
        print('EXPORTED',candidate.nq,candidate.nv,len(changes),report['max_surface_error_m'],flush=True)
    finally:env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cylinder-segments',type=int,default=64)
    export(parser.parse_args().cylinder_segments)
