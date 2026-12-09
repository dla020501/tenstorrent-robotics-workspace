from pathlib import Path
root=Path('/data/s2/minseok/vla7')
work=Path(__file__).parent.resolve()
s=(root/'flow_physics.py').read_text().replace("while con.recv()=='start':", """from pathlib import Path
from capture_video import Recorder
while True:
    command=con.recv()
    if command=='stop':break
    rec=Recorder(command,25)
""")
s=s.replace("    initial=observation();","    rec.write(e.env.unwrapped.sim.render(320,320,camera_name='top',device_id=0)[::-1])\n    initial=observation();")
s=s.replace("            n+=1;history", "            rec.write(e.env.unwrapped.sim.render(320,320,camera_name='top',device_id=0)[::-1])\n            n+=1;history")
s=s.replace("    con.send(('done'", "    rec.close()\n    con.send(('done'")
(work/'hammer_camera.py').write_text(s)
for fn in ['flow_roll','flow_extended_roll']:
 s=(root/(fn+'.py')).read_text()
 s=f"import sys\nfrom pathlib import Path\nsys.path.insert(0,{str(root)!r})\nwork=Path({str(work)!r})\n"+s
 s=s.replace("m=make().eval();res=json.loads(output.read_text())","m=make().eval();res={'rollouts':[]};output=work/'records/flow.json'")
 s=s.replace("output=output.parent/'flow_extended_rollout.json'", "output=work/'records/flow-extended.json'")
 s=s.replace("python flow_physics.py",f"python {work}/hammer_camera.py")
 s=s.replace("root/'logs/flow_physics.log'","work/'logs/hammer_camera.log'").replace("root/'logs/flow_extended_physics.log'","work/'logs/hammer_camera_extended.log'")
 prefix='flow' if fn=='flow_roll' else 'flow-extended'
 s=s.replace("conn.send('start')",f"conn.send(str(work/'videos'/('{prefix}-'+tr+'-'+ev+'.mp4')))")
 (work/(fn+'_capture.py')).write_text(s)
s=(root/'sim_eval.py').read_text().replace("root/'sim.py'","root/'smol_camera.py'").replace("conn.send('start')","conn.send(os.environ['VLA_CAPTURE_MP4'])")
(work/'smol_environment.py').write_text(s)
s=(root/'sim.py').read_text().replace("import pathlib,sys","import pathlib,sys\nfrom capture_video import Recorder")
s=s.replace("    done=False","    video=Recorder(cmd,20)\n    video.write(obs['agentview_image'][::-1,::-1])\n    done=False")
s=s.replace("gate.on=(i==len(acts)-1)", "gate.on=True").replace("            steps+=1", "            video.write(obs['agentview_image'][::-1,::-1])\n            steps+=1")
s=s.replace("    conn.send(('done'","    video.close()\n    conn.send(('done'")
(work/'smol_camera.py').write_text(s)
s=(root/'smol_matched.py').read_text().replace("from sim_eval import evaluate","from smol_environment import evaluate\nimport os")
s=s.replace("fp=out/'vla7/smol_matched.json'",f"work=Path({str(work)!r})\nfp=work/'records/smol.json'")
s=s.replace("    row=evaluate(action,", "    os.environ['VLA_CAPTURE_MP4']=str(work/'videos'/('smol-'+tr+'-'+ev+'.mp4'))\n    row=evaluate(action,")
(work/'smol_capture.py').write_text(s)
