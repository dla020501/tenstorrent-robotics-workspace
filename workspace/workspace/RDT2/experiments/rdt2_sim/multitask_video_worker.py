"""Four UR5e scenes for closed-loop NPU rollouts. Physics and rendering run here."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

from experiments.rdt2_sim.worker import imageio, load_controller_config
from experiments.rdt2_sim.bridge import controller_action, decode_chunk, poses
from robosuite.environments.manipulation.two_arm_lift import TwoArmLift
from PIL import Image
import numpy as np


def vessel(world, name, xy, radius, height, color, tilt):
    body = ET.SubElement(world, 'body', name=name, pos=f'{xy[0]} {xy[1]} 0.805')
    ET.SubElement(body, 'freejoint')
    ET.SubElement(body, 'inertial', pos=f'0 0 {height*.34}', mass='.104', diaginertia='0.0002 0.0002 0.00014')
    ET.SubElement(body, 'geom', type='cylinder', size=f'{radius} .003', rgba=color, group='1', mass='.04')
    for angle in np.linspace(0, 2*np.pi, 16, endpoint=False):
        c, s = np.cos(angle), np.sin(angle)
        r = radius + height * np.tan(tilt) / 2
        quat = (np.cos(angle/2)*np.cos(tilt/2), -np.sin(angle/2)*np.sin(tilt/2),
                np.cos(angle/2)*np.sin(tilt/2), np.sin(angle/2)*np.cos(tilt/2))
        ET.SubElement(body, 'geom', type='box', rgba=color, group='1', mass='.004',
                      pos=f'{r*c} {r*s} {height/2}', quat=' '.join(map(str,quat)),
                      size=f'.0025 {(radius+height*np.tan(tilt))*.201} {height/2/np.cos(tilt)}')


class VideoScene(TwoArmLift):
    def __init__(self, task):
        self.task = task
        super().__init__(robots=['UR5e','UR5e'], env_configuration='single-arm-opposed',
                         controller_configs=load_controller_config(default_controller='OSC_POSE'),
                         has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
                         control_freq=30, horizon=600, gripper_types=['Robotiq85Gripper']*2,
                         initialization_noise=None, hard_reset=False)

    def _load_model(self):
        super()._load_model()
        world = self.model.worldbody
        # View the entire workspace from the long side of the table.
        eye = np.array([.80, -.12, 1.45])
        backward = eye - [0, 0, .90]
        backward /= np.linalg.norm(backward)
        right = np.cross([0,0,1], backward)
        right /= np.linalg.norm(right)
        axes = np.r_[right, np.cross(backward, right)]
        ET.SubElement(world, 'camera', name='rollout_view', pos=' '.join(map(str,eye)),
                      xyaxes=' '.join(map(str,axes)), fovy='45')
        if self.task == 'stack':
            for name, xy, r, color in [('outer',(.07,-.13),.044,'.12 .59 .89 1'),
                                       ('middle',(-.08,.015),.037,'.97 .65 .10 1'),
                                       ('inner',(.06,.145),.030,'.89 .26 .23 1')]:
                vessel(world, name, xy, r, .085, color, .14)
        elif self.task == 'pour':
            vessel(world, 'bottle', (-.045,-.11), .035, .158, '.32 .84 .79 .48', 0)
            vessel(world, 'cup', (.045,.105), .045, .085, '.98 .64 .17 .83', .10)
            for i in range(12):
                x = -.045 + ((i%3)-1)*.014
                y = -.11 + (((i//3)%2)-.5)*.014
                z = .819 + (i//6)*.016
                body = ET.SubElement(world, 'body', name=f'drop{i}', pos=f'{x} {y} {z}')
                ET.SubElement(body, 'freejoint')
                ET.SubElement(body, 'inertial', pos='0 0 0', mass='.0009', diaginertia='1.52e-8 1.52e-8 1.52e-8')
                ET.SubElement(body, 'geom', type='sphere', size='.0065', mass='.0009',
                              group='1', rgba='.05 .30 .98 1')
        elif self.task == 'fold':
            cloth = ET.SubElement(world, 'flexcomp', name='towel', type='grid', dim='2',
                                  count='9 7 1', spacing='.032 .032 .032', pos='0 0 .812',
                                  mass='.12', radius='.0025', rgba='.88 .30 .43 1')
            ET.SubElement(cloth, 'edge', equality='true', damping='.015')
            ET.SubElement(cloth, 'contact', selfcollide='auto', internal='false', friction='1 .01 .001')

    def _reset_internal(self):
        super()._reset_internal()
        if self.task != 'lift':
            self.sim.data.set_joint_qpos(self.pot.joints[0], np.array([2,2,.15,1,0,0,0]))

    def progress(self):
        sim = self.sim
        data = sim.data._data
        if self.task == 'lift':
            h = float(sim.data.site_xpos[self.pot_center_id][2] - self.pot.top_offset[2] -
                      sim.data.site_xpos[self.table_top_id][2])
            both = all(self._check_grasp(gripper=r.gripper, object_geoms=getattr(self.pot,f'handle{i}_geoms'))
                       for i,r in enumerate(self.robots))
            return bool(self._check_success() and both), {'height_m':h,'both_grasp':bool(both)}
        if self.task == 'pour':
            cup = data.body('cup')
            local = np.array([data.body(f'drop{i}').xpos-cup.xpos for i in range(12)]) @ cup.xmat.reshape(3,3)
            inside = (np.linalg.norm(local[:,:2],axis=1)<.043+local[:,2]*.1) & (local[:,2]>.003) & (local[:,2]<.085)
            count = int(inside.sum())
            return count >= 9 and cup.xmat[-1]>.9, {'particles_in_cup':count}
        if self.task == 'stack':
            bodies = [data.body(name) for name in ('outer','middle','inner')]
            nested = []
            for parent, child in zip(bodies,bodies[1:]):
                offset = (child.xpos-parent.xpos) @ parent.xmat.reshape(3,3)
                nested.append(bool(np.linalg.norm(offset[:2])<.013 and .003<offset[2]<.075
                                   and min(parent.xmat[-1],child.xmat[-1])>.92))
            return all(nested) and abs(bodies[0].xpos[2]-.805)<.015, {'nested_pairs':sum(nested)}
        grid = data.flexvert_xpos.reshape(9,7,3)
        # Accept a single fold along either axis, with opposing hems aligned
        # on the table and the centre crease separated from the hems.
        options = []
        for g in (grid,grid.transpose(1,0,2)):
            gap = np.linalg.norm(g[0]-g[-1],axis=1).max()
            depth = np.linalg.norm(g[len(g)//2].mean(0)-g[0].mean(0))
            flat = g[:,:,2].max()-g[:,:,2].min()<.035 and abs(g[:,:,2].min()-.804)<.015
            width = np.linalg.norm(g[0,0]-g[0,-1])
            ok = gap<.045 and depth>(len(g)-1)*.032*.32 and width>(g.shape[1]-1)*.032*.75 and flat
            options.append((gap,ok))
        return any(p[1] for p in options), {'hem_gap_m':float(min(p[0] for p in options))}


def observe(env, folder, query):
    rgb = [env.sim.render(384,384,camera_name=f'robot{i}_eye_in_hand')[::-1] for i in (1,0)]
    path = folder/f'obs_{query:02}.jpg'
    Image.fromarray(np.concatenate(rgb,axis=1)).save(path,quality=95)
    return str(path)


def main():
    request = json.loads(input())
    folder = Path(request['folder'])
    folder.mkdir(parents=True)
    np.random.seed(request['seed'])
    env = VideoScene(request['task'])
    np.random.seed(request['seed'])
    env.reset()
    env.sim.forward()
    steps = query = streak = best = 0
    success_step = None
    initial = env.progress()
    assert not initial[0], initial
    trajectory = [initial[1]]
    with imageio.get_writer(folder/'episode.mp4',fps=10,codec='libx264',quality=8) as movie:
        movie.append_data(env.sim.render(640,480,camera_name='rollout_view')[::-1])
        while steps<600:
            print(json.dumps({'image':observe(env,folder,query)}),flush=True)
            actions = np.asarray(json.loads(input())['actions'],np.float32)
            targets = decode_chunk(poses(env),actions)
            np.save(folder/f'action_{query:02}.npy',actions)
            for i in range(24):
                control,_ = controller_action(env,[t[i] for t in targets],actions[i,[9,19]])
                env.step(control)
                steps += 1
                assert np.isfinite(env.sim.data.qpos).all()
                passed,metrics = env.progress()
                trajectory.append(metrics)
                streak = streak+1 if passed else 0
                best = max(streak,best)
                if streak==15 and success_step is None:
                    success_step = steps
                if steps%3==0:
                    movie.append_data(env.sim.render(640,480,camera_name='rollout_view')[::-1])
            query += 1
    warnings = env.sim.data._data.warning.number.tolist()
    assert not any(warnings), warnings
    result = dict(task=request['task'],seed=request['seed'],steps=steps,queries=query,
                  success_step=success_step,best_consecutive=best,success=success_step is not None,
                  mujoco_warning_counts=warnings,initial=trajectory[0],final=trajectory[-1])
    (folder/'trajectory.json').write_text(json.dumps(trajectory))
    (folder/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    env.close()


if __name__ == '__main__':
    main()
