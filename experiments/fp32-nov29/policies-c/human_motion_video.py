"""Render measured native PhysX world transforms against the matching motion-capture reference."""
import hashlib,json,os,pickle,subprocess
from pathlib import Path
from xml.etree.ElementTree import Element,SubElement,parse,tostring
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw
from capture_video import Recorder
root=Path(__file__).resolve().parent;dat=root/'human-motion'
with (dat/'OMOMO_sub1_largetable_013.pkl').open('rb') as f:demo=pickle.load(f)
up=Path('/data/s2/minseok/vla7/src/HumanVLA/data/humanoid_assets/amp_humanoid.xml')
geo={b.get('name'):b.findall('geom') for b in parse(up).iter('body')}
names=np.load(dat/'native-pd.npz')['bodies'].tolist()
assert set(names)==set(geo)
def model(c):
    world=Element('mujoco');wb=SubElement(world,'worldbody')
    SubElement(wb,'light',pos='0 0 5',dir='0 0 -1',directional='true');SubElement(wb,'geom',type='plane',size='6 6 .01',rgba='.35 .38 .4 1')
    for name in names:
        b=SubElement(wb,'body',name=name,mocap='true')
        for g in geo[name]:
            a={k:v for k,v in g.attrib.items() if k in ('name','type','size','pos','quat','euler','fromto')}
            a.update(type=g.get('type','capsule'),rgba=c)
            SubElement(b,'geom',a)
    m=mj.MjModel.from_xml_string(tostring(world,encoding='unicode'))
    return m,mj.MjData(m),mj.Renderer(m,240,320)
eng=[model('.55 .8 .34 1'),model('.29 .63 .91 1')]
rows=json.loads((root/'records/human-motion-roll.json').read_text());out=[]
for row in rows:
    frame=row['heldout_start_frame']
    z=np.load(root/row['trajectory']);meas=z['body']
    ref=np.concatenate([demo['rigid_body_pos'][frame+1:frame+62],demo['rigid_body_rot'][frame+1:frame+62]],axis=-1)
    assert len(ref)==len(meas)==61
    camera=mj.MjvCamera();camera.type=mj.mjtCamera.mjCAMERA_FREE;camera.distance=3.3;camera.azimuth=120;camera.elevation=-14
    center=meas[0,0,:3].astype(float);center[2]=.78;camera.lookat[:]=center
    target=(root/row['trajectory']).with_suffix('.mp4');vid=Recorder(target,30)
    for i in range(len(meas)):
        frames=[]
        for (m,d,r),pose in zip(eng,(meas[i],ref[i])):
            d.mocap_pos[:]=pose[:,:3];d.mocap_quat[:]=pose[:,[6,3,4,5]];mj.mj_forward(m,d);r.update_scene(d,camera=camera);frames.append(r.render())
        stack=Image.new('RGB',(640,273),(27,30,38));stack.paste(Image.fromarray(np.concatenate(frames,axis=1)),(0,0));draw=ImageDraw.Draw(stack)
        draw.text((6,246),f'PhysX | train {row["train"]}, infer {row["eval"]} | t={i/30:.2f} s',fill='white')
        draw.text((328,246),f'OMOMO reference | frame {frame+1+i}',fill='white');vid.write(stack)
    vid.close();out.append(dict(**row,video=str(target.relative_to(root)),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),frames=61,render='Exact PhysX positions/quaternions of all 15 bodies + original AMP humanoid primitive geometry. Right side is the public offline reference measured at the same nominal time.'))
for m,d,r in eng:r.close()
(root/'records/human-motion-videos.json').write_text(json.dumps(out,indent=2))
