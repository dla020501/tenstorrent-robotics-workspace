"""Add read-only body-state sampling to an otherwise unchanged replay of state 0."""
from pathlib import Path
root=Path(__file__).resolve().parent
s=(root/'sim.py').read_text().replace('import os,pathlib,sys','import os,pathlib,sys,json')
s=s.replace('    steps=0','''    steps=0
    obj=env.env.object_states_dict['alphabet_soup_1']
    target=env.env.object_states_dict['basket_1_contain_region']
    def snapshot(s,a):
        pos=obj.get_geom_state()['pos'].copy()
        goal=target.get_geom_state()['pos'].copy()
        return dict(step=s,object_m=pos.tolist(),basket_region_m=goal.tolist(),gripper_m=obs['robot0_eef_pos'].tolist(),object_basket_xy_m=float(np.linalg.norm((pos-goal)[:2])),contact=bool(target.check_contact(obj)),contained=bool(target.check_contain(obj)),arm=a)
    trace=[snapshot(0,None)]''').replace('            steps+=1','            steps+=1\n            trace.append(snapshot(steps,act))').replace('    recorder.finish(bool(done),steps)','''    recorder.finish(bool(done),steps)
    dest=pathlib.Path(__file__).parent/'results'/('physics-'+recorder.path.stem+'.json')
    dest.write_text(json.dumps(trace))''')
(root/'sim_physics.py').write_text(s)
s=(root/'residual_gain.py').read_text().replace("root/'sim.py'","root/'sim_physics.py'").replace("job=='extendedcpu'","job in ('extendedcpu','physics')")
(root/'physics_replay.py').write_text(s)
