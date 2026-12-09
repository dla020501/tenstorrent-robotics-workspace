"""공개 코드의 노이즈·명령과 정의가 명시된 진단 지표.

논문에 없는 Gaussian 표준편차나 드롭 임계치를 논문 값으로 만들어 넣지 않는다.
아래 드롭 임계치와 집계 방식은 공개 코드 대조를 위한 명시적 후보 정의다.
"""
import numpy as np
from .math_utils import quat_matrix,quat_mul


NOISE_PROFILES=('none','released_finetune','released_nrobot')
NOISE_CHANNELS=[(7,19,.01),(19,20,.2),(24,27,.2),(27,30,.05),(30,33,.15),(37,43,.01)]


def independent_rng(seed,stream):
    """조건을 바꿔도 물리·명령 난수까지 함께 달라지지 않게 분리한다."""
    return np.random.default_rng(np.random.SeedSequence([seed,stream]))


class ActorObservation:
    def __init__(self,seed,profile='none',pose_mode='continuous'):
        if profile not in NOISE_PROFILES:raise ValueError(profile)
        if pose_mode not in ('continuous','initial_2s'):raise ValueError(pose_mode)
        self.profile,self.pose_mode=profile,pose_mode
        self.rng=independent_rng(seed,1)
        self.last_key=None;self.additive=None;self.rotation=None;self.pose=None
        self.samples=0

    def __call__(self,clean,step):
        actor=clean.copy()
        # 배포 N-robot의 mask는 local pose를 마지막 값으로 유지한다.
        # ObsTerm.noise는 mask 함수 바깥에서 매 관측에 적용된다.
        if self.pose is None or self.pose_mode=='continuous' or step*.02<=2.:
            self.pose=clean[...,30:37].copy()
        if self.pose_mode=='initial_2s':actor[...,30:37]=self.pose
        if self.profile=='none':return actor
        # 웹·측정 코드가 같은 step의 관측을 다시 읽어도 새 잡음을 뽑지 않는다.
        if self.last_key!=step:
            self.last_key=step;self.samples+=1
            self.additive=np.zeros_like(clean)
            for start,end,width in NOISE_CHANNELS:
                self.additive[...,start:end]=self.rng.uniform(-width,width,clean[...,start:end].shape)
            axes=self.rng.normal(size=(*clean.shape[:-1],3))
            axes/=np.maximum(np.linalg.norm(axes,axis=-1,keepdims=True),1e-9)
            angles=self.rng.uniform(-np.pi/12,np.pi/12,(*clean.shape[:-1],1))
            self.rotation=np.concatenate([np.cos(angles/2),axes*np.sin(angles/2)],axis=-1)
        actor+=self.additive
        if self.profile=='released_finetune':
            # QuaternionNoiseCfg_v2(operation='abs'): 실제 방향을 dq로 대체한다.
            actor[...,33:37]=self.rotation
        else:
            # N-robot의 operation='add': dq * q 순서이며 q * dq가 아니다.
            for index in np.ndindex(clean.shape[:-1]):
                q=actor[index][33:37];q=q/np.linalg.norm(q)
                noisy=quat_mul(self.rotation[index],q)
                actor[index][33:37]=noisy/np.linalg.norm(noisy)
        return actor

    def describe(self):
        return {'profile':self.profile,'distribution':'none' if self.profile=='none' else 'uniform',
                'channels':[{'slice':[a,b],'half_width':c} for a,b,c in NOISE_CHANNELS],
                'quaternion_half_angle_rad':np.pi/12,
                'quaternion_operation':'abs' if self.profile=='released_finetune' else 'add',
                'pose_mode':self.pose_mode,'distinct_observation_samples':self.samples,
                'paper_gaussian_std_verified':False,'rng':'NumPy SeedSequence(seed, 1); 원본 torch 난수열과 bitwise 일치는 아님'}


class CommandSchedule:
    def __init__(self,seed,fixed=None,move_after=5.,dead_zone=.1):
        self.rng=independent_rng(seed,2);self.fixed=fixed;self.move_after=move_after
        self.dead_zone=dead_zone;self.next_time=-1.;self.events=[];self.command=None

    def at(self,seconds):
        if self.command is None or (self.fixed is None and seconds+1e-9>=self.next_time):
            sampled=np.asarray(self.fixed,dtype=float) if self.fixed is not None else self.rng.uniform([-.4,-.4,-.4,.1],[.4,.4,.4,.3])
            self.command=sampled.copy()
            self.command[:3][np.abs(self.command[:3])<self.dead_zone]=0.
            self.next_time=seconds+self.rng.uniform(3.,10.) if self.fixed is None else float('inf')
            self.events.append({'time':float(seconds),'sampled':sampled.tolist(),'processed':self.command.tolist(),
                                'next_resample_seconds':None if self.fixed is not None else self.next_time})
        current=self.command.copy()
        if seconds<self.move_after:current[:3]=0.
        return current


def tracking_summary(measurements,start_seconds=5.,drop_thresholds=(.02,.05)):
    """실패 episode를 제거하지 않고 관측 구간과 후보 집계들을 모두 남긴다."""
    rows=[r for r in measurements if r['time']>start_seconds+1e-9]
    if not rows:return {'samples':0,'window_start_seconds':start_seconds,'definition_verified_against_paper':False}
    linear=[];angular=[];height=[]
    for row in rows:
        rotation=quat_matrix(np.asarray(row['box_quaternion_wxyz']))
        com_vel=np.asarray(row['box_linear_velocity_world'])
        omega=np.asarray(row['box_angular_velocity_world'])
        root_vel=com_vel-np.cross(omega,rotation@np.array([0.,0.,.35]))
        # 배포 Isaac Lab의 root_lin_vel_b는 COM 속도에 대한 호환 alias다.
        v=rotation.T@com_vel;w=rotation.T@omega;command=np.asarray(row['command'])
        linear.append(v[:2]-command[:2]);angular.append(w[2]-command[2]);height.append(row['box_bottom_height']-command[3])
        row['box_root_linear_velocity_world']=root_vel.tolist()
    linear=np.asarray(linear);angular=np.asarray(angular);height=np.asarray(height)
    if not all(np.isfinite(x).all() for x in (linear,angular,height)):raise FloatingPointError('Non-finite evaluation metric')
    heights=np.array([r['box_bottom_height'] for r in rows])
    return {'samples':len(rows),'window_start_seconds':start_seconds,'window_end_seconds':rows[-1]['time'],
            'linear_frame':'payload actor frame; COM linear velocity (Isaac Lab root_lin_vel_b alias)',
            'linear_vector_rmse_m_s':float(np.sqrt(np.mean(np.sum(linear**2,axis=-1)))),
            'linear_component_rmse_m_s':float(np.sqrt(np.mean(linear**2))),
            'linear_axis_rmse_m_s':np.sqrt(np.mean(linear**2,axis=0)).tolist(),
            'angular_rmse_rad_s':float(np.sqrt(np.mean(angular**2))),'angular_mae_rad_s':float(np.mean(np.abs(angular))),
            'height_rmse_m':float(np.sqrt(np.mean(height**2))),'height_mae_m':float(np.mean(np.abs(height))),
            'sum_squared_linear_error':float(np.sum(linear**2)),'sum_squared_angular_error':float(np.sum(angular**2)),
            'sum_squared_height_error':float(np.sum(height**2)),
            'payload_threshold_sensitivity':[{'threshold_m':t,'never_lifted_in_window':bool(np.max(heights)<t),
                                               'any_below_threshold_in_window':bool(np.any(heights<t))} for t in drop_thresholds],
            'definition_verified_against_paper':False,
            'definition_note':'5초 이후 COM 속도 RMS/높이 MAE·RMS와 2/5cm 임계치 민감도. 논문 집계·드롭 임계치는 미확인.'}
