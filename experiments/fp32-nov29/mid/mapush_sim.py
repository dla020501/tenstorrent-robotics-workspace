"""MuJoCo transfer of MAPush cuboid. Physics + three frozen author control networks run on CPU."""
from copy import deepcopy
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from mapush_policy import UPSTREAM

def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])

def quat(rpy):
    return np.roll(Rotation.from_euler("xyz", rpy).as_quat(), 1)

def build_model(obstacles):
    path = UPSTREAM / "resources/robots/go1/xml/go1.xml"
    root = ET.fromstring(path.read_text().replace("objtype=site", 'objtype="site"'))
    root.find("compiler").set("meshdir", str(path.parents[1] / "meshes"))
    root.find("option").set("timestep", ".005")
    root.find("default").tail = None
    root.remove(root.find("size"))
    root.remove(root.find("sensor"))
    world = root.find("worldbody")
    floor = world.find("geom")
    floor.set("rgba", ".47 .51 .54 1")
    floor.attrib.pop("material")
    original = world.find("body")
    world.remove(original)
    motors = list(root.find("actuator"))
    root.find("actuator").clear()
    for i in range(2):
        robot = deepcopy(original)
        for node in robot.iter():
            if "name" in node.attrib:
                node.set("name", f"r{i}_" + node.get("name"))
            if node.tag == "geom" and node.get("mesh") == "trunk":
                node.set("rgba", [".18 .64 .92 1", ".95 .58 .12 1"][i])
        world.append(robot)
        for old in motors:
            m = deepcopy(old)
            m.set("name", f"r{i}_" + m.get("name"))
            m.set("joint", f"r{i}_" + m.get("joint"))
            root.find("actuator").append(m)
    box = ET.SubElement(world, "body", name="box", pos="0 0 .3")
    ET.SubElement(box, "freejoint")
    ET.SubElement(box, "inertial", pos="0 0 0", mass="4", diaginertia=".25 .25 .25")
    ET.SubElement(box, "geom", name="box_shape", type="box", size=".6 .6 .25", rgba=".29 .39 .70 1")
    goal = ET.SubElement(world, "body", name="target", mocap="true")
    ET.SubElement(goal, "geom", type="cylinder", size="1 .004", rgba=".22 .79 .42 .42", contype="0", conaffinity="0")
    for i, (x, y) in enumerate(obstacles):
        ET.SubElement(world, "geom", name=f"obstacle{i}", type="box", size=".5 .5 .5", pos=f"{x} {y} .1", rgba=".62 .20 .16 1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

class MapushEnv:
    def __init__(self, obstacles=()):
        self.model = build_model(obstacles)
        self.data = mujoco.MjData(self.model)
        self.robot_ids = [self.model.body(f"r{i}_trunk").id for i in range(2)]
        self.box_id = self.model.body("box").id
        self.root_q = [self.model.jnt_qposadr[self.model.body_jntadr[i]] for i in self.robot_ids + [self.box_id]]
        self.root_v = [self.model.jnt_dofadr[self.model.body_jntadr[i]] for i in self.robot_ids + [self.box_id]]
        # The released WTW policy's model order is FL, FR, RL, RR. MJCF joint/motor order is FR, FL, RR, RL.
        names = [f"r{i}_{leg}_{joint}" for i in range(2) for leg in ("FL","FR","RL","RR") for joint in ("hip","thigh","calf")]
        joint_ids = [self.model.joint(name+"_joint").id for name in names]
        self.q = self.model.jnt_qposadr[joint_ids].reshape(2,12)
        self.v = self.model.jnt_dofadr[joint_ids].reshape(2,12)
        self.motors = np.array([self.model.actuator(n).id for n in names]).reshape(2,12)
        self.nominal = np.array([.1,.8,-1.5,-.1,.8,-1.5,.1,1.,-1.5,-.1,1.,-1.5])
        self.limits = np.tile([20.,20.,25.],4)
        src = UPSTREAM / "mqe/utils/locomotion_checkpoints/walk_these_ways"
        self.adapt = torch.jit.load(str(src/"adaptation_module_latest.jit")).eval()
        self.body = torch.jit.load(str(src/"body_latest.jit")).eval()
        self.actuator = torch.jit.load(str(UPSTREAM/"resources/actuator_nets/unitree_go1.pt"), map_location="cpu").eval()
        self.renderer = None
        self.steps = 0

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model,self.data)
        self.steps = 0
        self.goal = rng.uniform(1.5,3.) * rotation(rng.uniform(0,2*np.pi))[:,0]
        self.data.mocap_pos[0] = [*self.goal,.006]
        for i,qadr in enumerate(self.root_q):
            rpy = [rng.uniform(-.01,.01),rng.uniform(-.01,.01),rng.uniform(-.01,2*np.pi)]
            if i < 2:
                xy = rng.uniform(1.2,1.3)*rotation(rng.uniform(-.01,2*np.pi))[:,0]
                self.data.qpos[qadr:qadr+3] = [*xy,.45]
                self.data.qpos[self.q[i]] = self.nominal*rng.uniform(.7,1.3,12)
                vadr = self.root_v[i]
                self.data.qvel[vadr:vadr+6] = rng.uniform(-.1,.1,6)
            else:
                self.data.qpos[qadr:qadr+3] = [0,0,.30]
            self.data.qpos[qadr+3:qadr+7] = quat(rpy)
        self.friction = float(rng.uniform(.5,.6))
        self.model.geom_friction[:,0] = self.friction
        self.model.geom_friction[:,1:] = [.005,.0001]
        self.low_obs = np.zeros((2,70), np.float32)
        self.low_obs[:,7:18] = [3,.5,0,0,.5,.08*.15,0,0,.25,.428,0]
        self.history = torch.zeros(2,2100)
        self.last = np.zeros((2,12),np.float32)
        self.penultimate = self.last.copy()
        self.act_history = np.zeros((2,12,6),np.float32)
        mujoco.mj_forward(self.model,self.data)
        return self.observe()

    def state(self):
        d = self.data
        return {"robots":d.xpos[self.robot_ids].copy(), "box":d.xpos[self.box_id].copy(), "target":self.goal.copy()}

    def init_hash(self):
        values=np.concatenate([self.data.qpos,self.data.qvel,self.goal,[self.friction]])
        return hashlib.sha256(values.astype("<f8").tobytes()).hexdigest()

    def observe(self):
        pos = self.data.xpos[self.robot_ids]
        rot = self.data.xmat[self.robot_ids].reshape(2,3,3)
        yaw = np.arctan2(rot[:,1,0],rot[:,0,0])
        box = self.data.xpos[self.box_id]
        brot = self.data.xmat[self.box_id].reshape(3,3)
        byaw = np.arctan2(brot[1,0],brot[0,0])
        return np.array([[*(rotation(-yaw[i])@(self.goal-pos[i,:2])), *(rotation(-yaw[i])@(box[:2]-pos[i,:2])),
                          (byaw-yaw[i])%(2*np.pi), *(rotation(-yaw[i])@(pos[1-i,:2]-pos[i,:2])),(yaw[1-i]-yaw[i])%(2*np.pi)]
                         for i in range(2)],dtype=np.float32)

    def distance(self):
        return float(np.linalg.norm(self.goal-self.data.xpos[self.box_id,:2]))

    @torch.no_grad()
    def step(self, action, outer_scale=.5):
        # Normal mid eval: mqe_openrl_wrapper multiplies by .5, then mid wrapper clamps/scales by .5.
        cmd = np.clip(np.asarray(action) * outer_scale, -1., 1.) * .5
        start_dist = self.distance()
        lo = self.low_obs
        lo[:,0:3] = -self.data.xmat[self.robot_ids].reshape(2,3,3)[:,2,:]
        lo[:,3:6] = cmd * np.array([2.,2.,.25])
        lo[:,18:30] = self.data.qpos[self.q]-self.nominal
        lo[:,30:42] = .05*self.data.qvel[self.v]
        lo[:,42:54], lo[:,54:66] = self.last, self.penultimate
        lo[:,66:70] = np.sin(2*np.pi*(self.steps*.02*3+np.array([.5,0.,0.,.5]))) if self.steps else 0
        self.history = torch.cat([self.history[:,70:],torch.from_numpy(lo)],dim=1)
        raw = self.body(torch.cat([self.history,self.adapt(self.history)],dim=1)).numpy()
        self.last, self.penultimate = raw, self.last
        target = .25*np.clip(raw,-10,10)
        target[:,::3] *= .5
        target += self.nominal
        for _ in range(4):
            hist = self.act_history
            hist[:,:,[2,1,5,4]] = hist[:,:,[1,0,4,3]]
            hist[:,:,0] = self.data.qpos[self.q]-target
            hist[:,:,3] = self.data.qvel[self.v]
            torque = self.actuator(torch.from_numpy(hist.reshape(24,6))).numpy().reshape(2,12)
            self.data.ctrl[self.motors] = np.clip(torque,-self.limits,self.limits)
            mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        self.steps += 1
        pos = self.data.xpos[self.robot_ids]
        box = self.data.xpos[self.box_id]
        rotations = self.data.xmat[self.robot_ids].reshape(2,3,3)
        roll = np.arctan2(rotations[:,2,1],rotations[:,2,2])
        pitch = np.arcsin(np.clip(-rotations[:,2,0],-1,1))
        separation = np.linalg.norm(pos[0]-pos[1])
        reasons=[]
        if np.any(np.abs(roll)>.8): reasons.append("roll")
        if np.any(np.abs(pitch)>1.6): reasons.append("pitch")
        if np.any(np.abs(pos[:,2]-.45)>.35) or abs(box[2]-.3)>.35: reasons.append("z_wave")
        if separation < .25: reasons.append("collision")
        dist = self.distance()
        success = dist < 1.
        reward = .325*(2*(start_dist-dist)-.01*dist) -.0025/(.02+separation/3)
        reward += 10.*success - 5.*bool(reasons)
        reward += .0015*(np.linalg.norm(self.data.qvel[self.root_v[2]:self.root_v[2]+2]) > .1)
        rewards = reward -.00075*(np.linalg.norm(pos-box,axis=1)+.5)**2
        br = self.data.xmat[self.box_id].reshape(3,3)
        rot = rotation(np.arctan2(br[1,0],br[0,0]))
        local = (pos[:,:2]-box[:2]) @ rot
        vertices = np.array([[-.6,-.6],[.6,-.6],[.6,.6],[-.6,.6]])
        edges = np.roll(vertices,-1,axis=0)-vertices
        offsets=local[:,None,:]-vertices
        nearest=vertices+np.clip((offsets*edges).sum(-1)/1.44,0,1)[:,:,None]*edges
        edge=np.linalg.norm(local[:,None,:]-nearest,axis=2).argmin(axis=1)
        normals = np.stack([-edges[:,1],edges[:,0]],axis=1)/1.2
        if dist:
            rewards += .004*((normals[edge] @ rot.T) @ ((self.goal-box[:2])/dist))
        done = success or bool(reasons) or self.steps>=1000
        info={"success":success, "reason":"goal" if success else "+".join(reasons) if reasons else "time_limit" if self.steps>=1000 else "",
              "distance_m":dist, "steps":self.steps}
        return self.observe(), rewards.astype(np.float32), done, info

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model,height=360,width=512)
        self.data.mocap_pos[0] = [*self.goal,.006]
        mujoco.mj_forward(self.model,self.data)
        cam = mujoco.MjvCamera()
        points = np.vstack([self.data.xpos[self.robot_ids,:2],self.data.xpos[self.box_id,:2],self.goal])
        cam.lookat[:] = [*(.5*(points.max(0)+points.min(0))),.1]
        cam.distance = max(4.3,1.85*np.max(np.ptp(points,axis=0))+1.7)
        cam.azimuth, cam.elevation = 63., -53.
        self.renderer.update_scene(self.data,camera=cam)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer: self.renderer.close()
