"""Original RSL-RL environment interface over the complete native NPU scene.

The current learner interface is explicitly Torch CPU. Physical stepping and the
frozen locomotion policy remain native TTNN; no CPU physics fallback is allowed.
This adapter does not claim the original domain randomization is implemented.
"""
from contextlib import contextmanager,ExitStack
from functools import lru_cache
import ast
import inspect
import textwrap
from unittest.mock import patch
import numpy as np
import torch
from .decplm_env import DecplmNpuEnv,MuJoCoVectorEnv,CONTROL_DT


def agent_batch(value):
    """Preserve the original wrapper's agent-major scene order."""
    value=np.asarray(value)
    return np.swapaxes(value,0,1).reshape((-1,)+value.shape[2:]).copy()


def timeout_masks(terminated,truncated):
    terminated=np.asarray(terminated,dtype=bool)
    truncated=np.asarray(truncated,dtype=bool)
    return truncated|(terminated.any(axis=1,keepdims=True)&~terminated)


@contextmanager
def native_physics_only():
    import mujoco
    with ExitStack() as audit:
        def forbidden(*args,**kwargs):raise RuntimeError('CPU physics attempted in original-runner NPU environment')
        for name in ('mj_step','mj_step1','mj_step2','mj_forward','mj_forwardSkip','mj_kinematics',
                     'mj_fwdPosition','mj_fwdVelocity','mj_fwdActuation','mj_fwdAcceleration','mj_Euler','mj_implicit'):
            if hasattr(mujoco,name):audit.enter_context(patch.object(mujoco,name,forbidden))
        yield


@lru_cache(maxsize=1)
def source_reset_without_forward():
    """Reuse original reset sampling; defer all FK/observations to NPU state.

    The original Python reset mixes sampling with a CPU mj_forward and returning
    observations. Strip exactly those two operations, failing on source drift.
    Keep every reset assignment, limit, sampling operation and RNG draw intact.
    """
    tree=ast.parse(textwrap.dedent(inspect.getsource(MuJoCoVectorEnv.reset)))
    class SamplingOnly(ast.NodeTransformer):
        forwards=0;returns=0
        def visit_Expr(self,node):
            call=node.value
            if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                and isinstance(call.func.value,ast.Name) and call.func.value.id=='mujoco' and call.func.attr=='mj_forward'):
                self.forwards+=1;return None
            return self.generic_visit(node)
        def visit_Return(self,node):
            call=node.value
            if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                    and isinstance(call.func.value,ast.Name) and call.func.value.id=='self' and call.func.attr=='observations'):
                raise RuntimeError('Unexpected source reset return; refuse partial adaptation')
            self.returns+=1;return ast.copy_location(ast.Return(ast.Constant(None)),node)
    transform=SamplingOnly();tree=transform.visit(tree)
    if transform.forwards!=1 or transform.returns!=1:raise RuntimeError('Source reset changed; revalidate the NPU reset adapter')
    ast.fix_missing_locations(tree);namespace=dict(MuJoCoVectorEnv.reset.__globals__)
    exec(compile(tree,MuJoCoVectorEnv.reset.__code__.co_filename,'exec'),namespace)
    return namespace['reset']


class TrainingNpuEnv(DecplmNpuEnv):
    def reset(self,indices=None):
        # Only first model/asset construction uses the existing CPU setup path.
        if getattr(self,'world',None) is None:return super().reset(indices)
        source_reset_without_forward()(self,indices)
        data=self.data[0]
        self.world.reset(data.qpos.copy(),data.qvel.copy(),data.ctrl.copy())
        self._sync_state()
        return self.observations()


def per_agent_termination(env):
    from decplm_mujoco.math_utils import quat_matrix
    result=np.zeros((env.num_envs,2),dtype=bool)
    for e,data in enumerate(env.data):
        for a,body in enumerate(env.base_ids):
            rotation=quat_matrix(data.xquat[body])
            roll=np.arctan2(rotation[2,1],rotation[2,2]);pitch=np.arcsin(np.clip(-rotation[2,0],-1,1))
            result[e,a]=abs(roll)>np.pi/4 or abs(pitch)>np.pi/4
        history=np.asarray(list(env.self_collision_history[e]),dtype=bool)
        if history.size:result[e]|=history.any(axis=0)
    return result


class OriginalRslVecEnv:
    """The original 2-agent runner's API, with explicit CPU learner tensors."""
    num_agents=2;num_actions=9;num_obs=52;num_privileged_obs=104
    device='cpu'
    def __init__(self,env=None,**kwargs):
        self.env=env if env is not None else TrainingNpuEnv(**kwargs)
        self.num_envs=self.env.num_envs
        self.max_episode_length=round(self.env.episode_seconds/CONTROL_DT)
        self.physics_steps=0;self.reset_count=0
        self.progress=None

    @property
    def unwrapped(self):return self.env

    @property
    def episode_length_buf(self):return torch.from_numpy(self.env.episode_steps.copy())

    @episode_length_buf.setter
    def episode_length_buf(self,value):
        from decplm_mujoco.episode_contract import validate_initial_steps
        if getattr(self.env,'_initial_clock_set',False) or np.any(self.env.episode_steps) or self.env.world.steps:
            raise RuntimeError('Initial episode counter can only be randomized before physical stepping')
        steps=validate_initial_steps(np.asarray(value.cpu()),self.num_envs,self.env.episode_seconds,CONTROL_DT)
        self.env.resample_time+=steps*CONTROL_DT
        self.env.episode_steps[:]=steps;self.env.elapsed=steps*CONTROL_DT
        self.env._initial_clock_set=True

    @staticmethod
    def _observations(values):
        actor,critic=values
        actor=torch.from_numpy(agent_batch(actor));critic=torch.from_numpy(agent_batch(critic))
        return actor,{'observations':{'policy':actor,'critic':critic}}

    def get_observations(self):return self._observations(self.env.observations())

    def reset(self):
        with native_physics_only():values=self.env.reset()
        self.reset_count+=self.num_envs
        return self._observations(values)

    def step(self,actions):
        if not isinstance(actions,torch.Tensor) or actions.device.type!='cpu':
            raise ValueError('Original runner adapter currently accepts explicit Torch CPU learner actions')
        if tuple(actions.shape)!=(self.num_envs*self.num_agents,9):raise ValueError('Original agent action shape mismatch')
        values=actions.detach().numpy().reshape(2,self.num_envs,9).swapaxes(0,1).copy()
        with native_physics_only():
            actor,critic,reward,terminated,truncated,info=self.env.step(values)
            self.physics_steps+=4
            agent_terminal=per_agent_termination(self.env)
            if not np.array_equal(agent_terminal.any(axis=1),terminated):
                raise RuntimeError('Shared and per-agent termination contracts disagree')
            timeouts=timeout_masks(agent_terminal,np.repeat(truncated[:,None],2,axis=1))
            rewards=torch.from_numpy(agent_batch(np.asarray(reward).copy()))
            dones=torch.from_numpy(np.tile(terminated|truncated,2))
            terminal_values=self._observations((actor,critic))[1]['observations']
            ended=np.flatnonzero(terminated|truncated)
            if len(ended):
                actor,critic=self.env.reset(ended);self.reset_count+=len(ended)
        obs,extras=self._observations((actor,critic))
        extras['time_outs']=torch.from_numpy(agent_batch(timeouts))
        extras['terminal_observations']=terminal_values
        extras['physics_backend']='native-ttnn';extras['physics_cpu_fallback']=False
        if self.progress is not None:self.progress()
        return obs,rewards,dones,extras

    def close(self):self.env.close()
