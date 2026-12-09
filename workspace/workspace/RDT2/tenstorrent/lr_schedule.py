"""Host scalar cosine/warmup schedule matching the original RDT2 Trainer.

Only optimizer hyperparameter metadata is computed here; tensor operations
and parameter updates remain native. State is checkpoint-header compatible.
"""
import math


def cosine_learning_rate(step,base_lr=1e-4,warmup_steps=500,total_steps=10000):
    assert step >= 0 and 0 <= warmup_steps < total_steps and base_lr >= 0
    if step < warmup_steps:
        return base_lr*(float(step)/float(max(1,warmup_steps)))
    progress = float(step-warmup_steps)/float(max(1,total_steps-warmup_steps))
    return base_lr*max(0.0,0.5*(1.0+math.cos(math.pi*progress)))


class CosineWarmup:
    def __init__(self,optimizer,base_lr=1e-4,warmup_steps=500,total_steps=10000):
        self.optimizer = optimizer
        self.base_lr,self.warmup_steps,self.total_steps = base_lr,warmup_steps,total_steps
        self.completed_steps = 0
        # Record the immutable base before warmup sets current LR to zero.
        assert math.isclose(optimizer.get_initial_lr(),base_lr,rel_tol=1e-6)
        optimizer.set_lr(cosine_learning_rate(0,base_lr,warmup_steps,total_steps))

    def step(self):
        self.completed_steps += 1
        self.optimizer.set_lr(cosine_learning_rate(self.completed_steps,self.base_lr,self.warmup_steps,self.total_steps))

    def state_dict(self):
        return {'base_lr':self.base_lr,'warmup_steps':self.warmup_steps,'total_steps':self.total_steps,
                'completed_steps':self.completed_steps}

    def load_state_dict(self,state):
        assert set(state) == {'base_lr','warmup_steps','total_steps','completed_steps'}
        assert (state['base_lr'],state['warmup_steps'],state['total_steps']) == (self.base_lr,self.warmup_steps,self.total_steps)
        self.completed_steps = state['completed_steps']
        self.optimizer.set_lr(cosine_learning_rate(self.completed_steps,self.base_lr,self.warmup_steps,self.total_steps))
