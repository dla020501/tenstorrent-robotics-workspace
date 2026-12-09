"""The recorder must preserve original PPO parameters, optimizer and RNG exactly."""
import copy
import sys

import torch

from .storage import ROOT
from .decplm_rsl import MuJoCoVectorEnv,OriginalRslVecEnv
from .decplm_train import original_runner_config,cpu_checkpoint
from .decplm_learner_capture import LearnerCapture


def algorithm_fixture(tmp_path):
    project=ROOT/'Decentralized-Pinch-Lift-Move'
    sys.path[:0]=[str(project/'drail_learning/rsl_rl_drail'),str(project/'drail_learning/rsl_rl_demarl')]
    from rsl_rl_demarl.runners import OnPolicyRunner
    from decplm_mujoco.paths import HIGH_CHECKPOINT
    torch.set_num_threads(1);torch.manual_seed(42)
    env=MuJoCoVectorEnv(num_envs=1,seed=42,training=False,low_noise=False)
    try:
        adapter=OriginalRslVecEnv(env=env)
        runner=OnPolicyRunner(adapter,original_runner_config(),log_dir=None,device='cpu')
        runner.load(str(cpu_checkpoint(HIGH_CHECKPOINT,tmp_path/'input.pt')),load_optimizer=True,strict=True)
        algorithm=runner.alg;observation,extras=adapter.get_observations();critic=extras['observations']['critic']
        with torch.no_grad():
            for step in range(24):
                algorithm.act(observation,critic)
                algorithm.process_env_step(torch.tensor([.01*step,.02*step]),torch.zeros(2,dtype=torch.bool),{})
            algorithm.compute_returns(critic)
        return algorithm,env
    except BaseException:env.close();raise


def test_original_ppo_capture_does_not_change_updates_or_random_stream(tmp_path):
    original,env=algorithm_fixture(tmp_path)
    try:
        recorded=copy.deepcopy(original)
        capture=LearnerCapture(recorded,tmp_path/'capture');optimizer_step=recorded.optimizer.step
        def observed_step(*args,**kwargs):
            values=capture.before_step();result=optimizer_step(*args,**kwargs);capture.after_step(values);return result
        recorded.optimizer.step=observed_step
        before=torch.get_rng_state();expected_losses=original.update();expected_rng=torch.get_rng_state()
        torch.set_rng_state(before);actual_losses=recorded.update()
        assert torch.equal(torch.get_rng_state(),expected_rng)
        assert actual_losses==expected_losses
        for actual,expected in zip(recorded.policy.parameters(),original.policy.parameters()):
            assert torch.equal(actual,expected)
            for name in ('step','exp_avg','exp_avg_sq'):
                assert torch.equal(recorded.optimizer.state[actual][name],original.optimizer.state[expected][name])
        assert len(capture.report['cases'])==20
    finally:env.close()


def test_tensor_update_loop_preserves_original_order_schedule_and_rng(tmp_path):
    import os,site
    import numpy as np
    from contextlib import nullcontext
    os.environ['JAX_PLATFORMS']='cpu'
    site.addsitedir(str(ROOT/'.venv-mjx/lib/python3.12/site-packages'))
    import jax
    from .jax_ppo import parameter_layout,functions,flatten,BATCH_FIELDS
    from .decplm_native_learner import PPOUpdateLoop
    original,env=algorithm_fixture(tmp_path)
    try:
        adapted=copy.deepcopy(original)
        class IndependentJaxEngine:
            def __init__(self,algorithm):
                self.algorithm=algorithm;self.parameters=list(algorithm.policy.named_parameters())
                self.layout=parameter_layout([{'name':n,'shape':list(p.shape)} for n,p in self.parameters])
                config={name:getattr(algorithm,name) for name in ('clip_param','entropy_coef','value_loss_coef',
                    'max_grad_norm','use_clipped_value_loss','normalize_advantage_per_mini_batch')}
                group=algorithm.optimizer.param_groups[0];config.update(betas=group['betas'],epsilon=group['eps'])
                self.functions={n:jax.jit(f,backend='cpu') for n,f in functions(self.layout,config).items()}
                values={}
                for name,p in self.parameters:
                    values['parameter.'+name]=p.detach().numpy().copy()
                    for key in ('exp_avg','exp_avg_sq'):values[key+'.'+name]=algorithm.optimizer.state[p][key].numpy().copy()
                self.state=[flatten(values,self.layout,prefix) for prefix in ('parameter.','exp_avg.','exp_avg_sq.')]
                self.state.append(np.asarray(float(algorithm.optimizer.state[self.parameters[0][1]]['step']),dtype='float32'))
            def autograd_guard(self):return nullcontext()
            def begin_update(self):pass
            def abort_update(self):pass
            def gradient(self,values):
                self.grad,metrics=self.functions['gradient'](self.state[0],*[values[n] for n in BATCH_FIELDS])
                return np.asarray(metrics)
            def adam(self,lr):
                self.state=list(self.functions['adam'](*self.state,np.asarray(lr,dtype='float32'),self.grad))
            def finish_update(self):
                vector,first,second,count=[np.asarray(x) for x in self.state]
                with torch.no_grad():
                    for (name,p),r in zip(self.parameters,self.layout):
                        p.copy_(torch.from_numpy(vector[r['start']:r['stop']].copy().reshape(r['shape'])))
                        for key,v in [('exp_avg',first),('exp_avg_sq',second)]:
                            self.algorithm.optimizer.state[p][key]=torch.from_numpy(v[r['start']:r['stop']].copy().reshape(r['shape']))
                        self.algorithm.optimizer.state[p]['step']=torch.tensor(float(count))
        engine=IndependentJaxEngine(adapted);loop=PPOUpdateLoop(adapted,engine)
        rng=torch.get_rng_state();expected_losses=original.update();expected_rng=torch.get_rng_state()
        torch.set_rng_state(rng);actual_losses=loop.update()
        assert torch.equal(torch.get_rng_state(),expected_rng)
        assert loop.updates==20 and adapted._update_count==original._update_count
        assert adapted.learning_rate==original.learning_rate
        for key in expected_losses:np.testing.assert_allclose(actual_losses[key],expected_losses[key],atol=1e-4,rtol=1e-4)
        for actual,expected in zip(adapted.policy.parameters(),original.policy.parameters()):
            torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)
            for key in ('step','exp_avg','exp_avg_sq'):
                torch.testing.assert_close(adapted.optimizer.state[actual][key],original.optimizer.state[expected][key],atol=1e-4,rtol=1e-4)
    finally:env.close()
