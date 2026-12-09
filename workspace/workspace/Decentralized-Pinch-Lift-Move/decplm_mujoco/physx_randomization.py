"""공개 finetuning event의 범위를 독립 PhysX API로 적용하고 읽어서 검증한다.

각 질량·관성·재질·gain의 실제 적용값을 남긴다. 배포 Isaac Lab과 NumPy의
난수열 순서까지 같다는 주장이 아니며 범위·연산·좌표계의 대조용 구현이다.
"""
import re
import numpy as np
from .evaluation_protocol import independent_rng
from .math_utils import quat_matrix,yaw_quat
from .convert_assets import LEG_JOINT_NAMES,ARM_JOINT_NAMES


class ReleasedRandomization:
    def __init__(self,env,seed,enabled=False,initial_jitter=False):
        self.env=env;self.rng=independent_rng(seed,3);self.enabled=enabled
        self.audit={'profile':'released_finetune_ranges' if enabled else 'none',
                    'initial_base_jitter':initial_jitter,'property_checks':[],
                    'external_force_events':[],'bitwise_isaaclab_rng_equivalence':False,
                    'scope':'질량·관성·gain·재질·지속 외력. payload mass는 장면의 평가 질량을 유지함.'}
        self.forces={};self.next_times={};self.links=env._read(env.Kind.ARTICULATION_LINK,'position')
        self.leg_kp=np.full((2,12),25.);self.leg_kd=np.full((2,12),.5)
        if initial_jitter:self._initial_pose()
        if enabled:
            self._masses();self._gains();self._materials()
            for event in ['payload','robot_0','robot_1']:self.next_times[event]=float(self.rng.uniform(5.,10.))
        env._sync_state()

    def _set_checked(self,kind,attribute,values):
        self.env._write_rows(kind,attribute,values)
        actual=self.env._read(kind,attribute)
        maximum=max((float(np.max(np.abs(np.asarray(actual[p])-np.asarray(v)))) for p,v in values.items() if np.size(v)),default=0.)
        if not np.isfinite(maximum) or maximum>2e-5:
            worst=max(values,key=lambda p:float(np.max(np.abs(np.asarray(actual[p])-np.asarray(values[p])))) if np.size(values[p]) else 0.)
            raise RuntimeError(f'PhysX {attribute} 읽기 대조 실패: {maximum}, {worst}, requested={values[worst]}, actual={actual[worst]}')
        self.audit['property_checks'].append({'kind':int(kind),'attribute':attribute,'max_abs_readback_error':maximum,
                                              'passed':True,'requested':{p:np.asarray(v).tolist() for p,v in values.items()}})

    def _initial_pose(self):
        positions=self.env._read(self.env.Kind.ARTICULATION,'rootPosition')
        orientations=self.env._read(self.env.Kind.ARTICULATION,'rootOrientation')
        perturbations=[]
        for p in positions:
            agent=int(p.split('/')[2].split('_')[-1])
            delta=self.rng.uniform([-.05,-.1,-np.pi/18],[.05,.1,np.pi/18])
            positions[p]=np.asarray(positions[p])+[delta[0],delta[1],0.]
            orientations[p]=yaw_quat(agent*np.pi+delta[2])[[1,2,3,0]]
            perturbations.append({'agent':agent,'dx_m':delta[0],'dy_m':delta[1],'dyaw_rad':delta[2]})
        self._set_checked(self.env.Kind.ARTICULATION,'rootPosition',positions)
        self._set_checked(self.env.Kind.ARTICULATION,'rootOrientation',orientations)
        self.audit['initial_pose_perturbations']=perturbations

    def _masses(self):
        masses=self.env._read(self.env.Kind.ARTICULATION_LINK,'mass')
        inertia=self.env._read(self.env.Kind.ARTICULATION_LINK,'inertia')
        for path in sorted(masses):
            name=path.split('/')[-1]
            if re.fullmatch(r'base|Head_.*|.*foot|.*calf|.*thigh|.*hip|Link.*',name):
                factor=float(self.rng.uniform(.75,1.25))
                masses[path]=float(masses[path])*factor;inertia[path]=np.asarray(inertia[path])*factor
        self._set_checked(self.env.Kind.ARTICULATION_LINK,'mass',masses)
        self._set_checked(self.env.Kind.ARTICULATION_LINK,'inertia',inertia)

    def _gains(self):
        stiffness=self.env._read(self.env.Kind.ARTICULATION_JOINT,'jointStiffness')
        damping=self.env._read(self.env.Kind.ARTICULATION_JOINT,'jointDamping')
        for path in sorted(stiffness):
            name=path.split('/')[-1];agent=int(path.split('/')[2].split('_')[-1])
            kp,kd=self.rng.uniform(.75,1.25,2)
            if name in ARM_JOINT_NAMES:
                stiffness[path]=[np.radians(200.)*kp];damping[path]=[np.radians(25.)*kd]
            elif name in LEG_JOINT_NAMES:
                i=LEG_JOINT_NAMES.index(name);self.leg_kp[agent,i]*=kp;self.leg_kd[agent,i]*=kd
        self._set_checked(self.env.Kind.ARTICULATION_JOINT,'jointStiffness',stiffness)
        self._set_checked(self.env.Kind.ARTICULATION_JOINT,'jointDamping',damping)
        self.audit.update(leg_kp_nm_per_rad=self.leg_kp.tolist(),leg_kd_nm_s_per_rad=self.leg_kd.tolist())

    def _materials(self):
        kind=self.env.Kind.ARTICULATION_LINK;counts=self.env._read(kind,'shapeCount')
        static=self.env._read(kind,'staticFriction');dynamic=self.env._read(kind,'dynamicFriction')
        buckets={a:self.rng.uniform([.3,.3],[1.,.8],(64,2)) for a in range(2)}
        self.audit['material_buckets']={str(a):v.tolist() for a,v in buckets.items()}
        for p in sorted(static):
            count=int(counts[p]);agent=int(p.split('/')[2].split('_')[-1])
            sample=buckets[agent][self.rng.integers(0,64,count)]
            # shapeCount 이후는 SDK의 padding이며 실제 collision shape가 아니다.
            static[p]=np.asarray(static[p]);dynamic[p]=np.asarray(dynamic[p])
            static[p][:count]=50. if p.endswith('/ContactPad') else sample[:,0]
            dynamic[p][:count]=50. if p.endswith('/ContactPad') else sample[:,1]
        self._set_checked(kind,'staticFriction',static)
        self._set_checked(kind,'dynamicFriction',dynamic)

    def update_events(self,seconds):
        if not self.enabled:return
        for event,due in self.next_times.items():
            if seconds+1e-9<due:continue
            if event=='payload':self.forces['/World/Payload']=np.ones(3)
            else:
                agent=int(event[-1])
                for p in self.links:
                    if p.startswith(f'/World/Robot_{agent}/') and p.endswith(('/base','/ContactPad')):
                        self.forces[p]=self.rng.uniform(-2.,2.,3)
            self.next_times[event]=float(seconds+self.rng.uniform(5.,10.))
            self.audit['external_force_events'].append({'time':float(seconds),'event':event,'next_time':self.next_times[event],
                'local_forces_newtons':{p:v.tolist() for p,v in self.forces.items() if (p=='/World/Payload' if event=='payload' else p.startswith(f'/World/Robot_{event[-1]}/'))}})

    def apply_forces(self):
        if not self.forces:return
        # Isaac Lab은 버퍼에 저장한 body-local 외력을 다음 event까지 매 substep 적용한다.
        # ovphysx의 force는 WORLD frame이며 매 step 소비되므로 매번 변환해 다시 쓴다.
        orientations=self.env._read(self.env.Kind.ARTICULATION_LINK,'orientation')
        values={p:(quat_matrix(np.asarray(q)[[3,0,1,2]])@self.forces[p] if p in self.forces else np.zeros(3)) for p,q in orientations.items()}
        self.env._write_rows(self.env.Kind.ARTICULATION_LINK,'force',values)
        if '/World/Payload' in self.forces:
            q=self.env._read(self.env.Kind.RIGID_BODY,'orientation')['/World/Payload']
            self.env._write_rows(self.env.Kind.RIGID_BODY,'force',{'/World/Payload':quat_matrix(np.asarray(q)[[3,0,1,2]])@self.forces['/World/Payload']})
