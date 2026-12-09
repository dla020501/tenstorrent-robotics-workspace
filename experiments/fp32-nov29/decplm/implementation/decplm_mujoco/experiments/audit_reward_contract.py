"""원본/수정 wrapper를 직접 실행해 설정 전달 차이와 보상 정의 차이를 보존한다."""
import ast
import hashlib
import json
import subprocess
from types import SimpleNamespace
import torch
from ..constellation import reward_spec
from ..paths import ROOT,OUTPUTS
from ..report import atomic_json


def probe_wrapper(source):
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='frame_keypoint_velocity_reward_timed')
    class Parent:
        def __call__(self,env,source_frame_cfg,target_frame_cfg,source_command_name,kp_extent_ranges,
                     kp_type='cube',num_points=1,lin_xy_vel_idx=[0,1],ang_z_vel_idx=[2],std=.1,
                     debug_vis=False,debug_vis_args=None):
            self.settings={'kp_type':kp_type,'num_points':num_points,'std':std,
                           'lin_xy_vel_idx':lin_xy_vel_idx,'ang_z_vel_idx':ang_z_vel_idx}
            return torch.ones_like(env.episode_length_buf,dtype=torch.float32)
    # Isaac Lab 없이도 원본 클래스 본문을 바꾸지 않고 실제 super 호출을 관찰한다.
    module=ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),cls],type_ignores=[]))
    scope={'frame_keypoint_velocity_reward':Parent,'torch':torch}
    exec(compile(module,'actual_reward_wrapper','exec'),scope)
    wrapper=scope[cls.name]();env=SimpleNamespace(episode_length_buf=torch.tensor([199,200,500,501]),step_dt=.02)
    result=wrapper(env,'payload','robot','command',num_points=3,std=.3,time_range=(4.,10.))
    return {'received':wrapper.settings,'boundary_times_s':[3.98,4.,10.,10.02],'reward':result.tolist()}


def main():
    relative='drail_extensions/drail_extensions/research_bikram/mdp/rewards.py'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    before=subprocess.check_output(['git','show',f'{commit}:{relative}'],cwd=ROOT,text=True)
    after=(ROOT/relative).read_text();old=probe_wrapper(before);new=probe_wrapper(after)
    passed=(old['received']['num_points']==1 and old['received']['std']==.1
            and new['received']['num_points']==3 and new['received']['std']==.3
            and new['reward']==[0.,1.,1.,0.])
    result={'source':relative,'public_commit':commit,'before_sha256':hashlib.sha256(before.encode()).hexdigest(),
            'after_sha256':hashlib.sha256(after.encode()).hexdigest(),'before':old,'after':new,'wrapper_contract_passed':passed,
            'reward_spec':reward_spec(),'paper_url':'https://arxiv.org/html/2509.14342v3',
            'paper_reproduced':False,'scope':'설정 전달 및 원본 함수 산식 대조. 이미 학습된 공개 가중치에 수정된 보상이 소급 적용되는 것은 아니다.'}
    atomic_json(OUTPUTS/'reproduction/reward_contract.json',result)
    print(json.dumps(result,ensure_ascii=False))
    if not passed:raise RuntimeError('원본/수정 wrapper의 인자 전달 검증 실패')


if __name__=='__main__':main()
