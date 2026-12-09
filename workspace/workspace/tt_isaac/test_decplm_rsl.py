"""Original-wrapper and source-reset fidelity, without opening NPU hardware."""
import ast
import copy
import itertools
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
import numpy as np
import torch
import mujoco
from .storage import ROOT
from .decplm_rsl import agent_batch,timeout_masks,source_reset_without_forward,native_physics_only,MuJoCoVectorEnv,OriginalRslVecEnv


class OriginalRunnerContracts(unittest.TestCase):
    def test_original_runner_loads_checkpoint_actor_critic_and_optimizer(self):
        import sys
        from .decplm_train import original_runner_config,cpu_checkpoint
        project=ROOT/'Decentralized-Pinch-Lift-Move'
        sys.path[:0]=[str(project/'drail_learning/rsl_rl_drail'),str(project/'drail_learning/rsl_rl_demarl')]
        from rsl_rl_demarl.runners import OnPolicyRunner
        from decplm_mujoco.paths import HIGH_CHECKPOINT
        from decplm_mujoco.policy import load_policy
        reference=MuJoCoVectorEnv(num_envs=1,seed=42,training=False,low_noise=False)
        try:
            env=OriginalRslVecEnv(env=reference)
            runner=OnPolicyRunner(env,original_runner_config(),log_dir=None,device='cpu')
            with tempfile.TemporaryDirectory() as directory:
                materialized=cpu_checkpoint(HIGH_CHECKPOINT,Path(directory)/'checkpoint.pt')
                runner.load(str(materialized),load_optimizer=True,strict=True)
            expected=load_policy();obs,info=env.get_observations()
            with torch.no_grad():
                torch.testing.assert_close(runner.alg.policy.actor(obs),expected.actor(obs),rtol=0,atol=0)
                torch.testing.assert_close(runner.alg.policy.critic(info['observations']['critic']),
                                           expected.critic(info['observations']['critic']),rtol=0,atol=0)
            self.assertTrue(runner.alg.optimizer.state)
            # A CPU oracle can supply initialization observations, but can
            # NEVER accidentally supply physics to this native-only adapter.
            original_step=reference.step
            reference.step=lambda actions:original_step(actions,lambda obs:np.zeros((1,2,12),dtype='float32'))
            with self.assertRaisesRegex(RuntimeError,'CPU physics attempted'):
                env.step(torch.zeros((2,9)))
        finally:reference.close()

    def test_agent_major_batch_order_preserves_scene_identity(self):
        values=np.array([[[10],[11]],[[20],[21]],[[30],[31]]],dtype='float32')
        np.testing.assert_array_equal(agent_batch(values),[[10],[20],[30],[11],[21],[31]])

    def test_timeouts_match_original_wrapper_for_all_two_scene_termination_patterns(self):
        source=ROOT/'Decentralized-Pinch-Lift-Move/drail_extensions/drail_extensions/core/isaaclab_rsl_rl/utils/vecenv_demarl_wrapper.py'
        tree=ast.parse(source.read_text())
        owner=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='VecEnvDemarlWrapper')
        fn=copy.deepcopy(next(node for node in owner.body if isinstance(node,ast.FunctionDef) and node.name=='_get_time_outs'))
        fn.decorator_list=[];module=ast.Module([fn],type_ignores=[]);ast.fix_missing_locations(module)
        namespace={'torch':torch};exec(compile(module,str(source),'exec'),namespace)
        original=namespace['_get_time_outs'];env=SimpleNamespace(num_agents=2,_debug=False)
        for terminal_bits in itertools.product((False,True),repeat=4):
            terminated=np.array(terminal_bits).reshape(2,2)
            for timeout_bits in itertools.product((False,True),repeat=2):
                truncated=np.repeat(np.array(timeout_bits)[:,None],2,axis=1)
                t={key:torch.from_numpy(terminated[:,a].copy()) for a,key in enumerate(('done','done_1'))}
                u={key:torch.from_numpy(truncated[:,a].copy()) for a,key in enumerate(('done','done_1'))}
                expected=original(env,t,u).numpy()
                np.testing.assert_array_equal(agent_batch(timeout_masks(terminated,truncated)),expected)

    def test_source_reset_keeps_sampled_state_observations_and_rng_without_cpu_forward(self):
        for training in (False,True):
            reference=MuJoCoVectorEnv(num_envs=1,seed=321,training=training,low_noise=False)
            actual=MuJoCoVectorEnv(num_envs=1,seed=321,training=training,low_noise=False)
            try:
                expected=reference.reset([0])
                with native_physics_only():source_reset_without_forward()(actual,[0])
                for name in ('qpos','qvel','ctrl'):
                    np.testing.assert_array_equal(getattr(actual.data[0],name),getattr(reference.data[0],name))
                for name in ('command','resample_time','contact_offsets','contact_rotations','episode_steps'):
                    np.testing.assert_array_equal(getattr(actual,name),getattr(reference,name))
                # Independent CPU oracle only AFTER the audited reset function;
                # production TrainingNpuEnv gets these frames from NPU FK.
                mujoco.mj_forward(actual.model,actual.data[0])
                for got,want in zip(actual.observations(),expected):np.testing.assert_array_equal(got,want)
                self.assertEqual(actual.rng.bit_generator.state,reference.rng.bit_generator.state)
            finally:reference.close();actual.close()

    def test_initial_episode_clock_does_not_advance_physics(self):
        env=SimpleNamespace(num_envs=1,episode_seconds=15.,episode_steps=np.zeros(1,dtype='int64'),
                            elapsed=np.zeros(1),resample_time=np.array([6.]),world=SimpleNamespace(steps=0))
        adapter=OriginalRslVecEnv(env=env)
        adapter.episode_length_buf=torch.tensor([123])
        np.testing.assert_array_equal(env.episode_steps,[123]);self.assertEqual(env.world.steps,0)
        np.testing.assert_allclose(env.resample_time,[8.46]);np.testing.assert_allclose(env.elapsed,[2.46])
        with self.assertRaisesRegex(RuntimeError,'only be randomized'):adapter.episode_length_buf=torch.tensor([234])


if __name__=='__main__':unittest.main()
