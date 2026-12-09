"""공개 storage의 실제 generator와 epoch별 샘플 순서를 대조한다."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from ..paths import ROOT,OUTPUTS
from ..report import atomic_json
from ..train import minibatch_indices

SOURCE=ROOT/'drail_learning/rsl_rl_demarl/rsl_rl_demarl/storage/rollout_storage.py'


def compare(size,batches,epochs):
    tree=ast.parse(SOURCE.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RolloutStorage')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='mini_batch_generator')
    scope={'torch':torch};exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(SOURCE),'exec'),scope)
    data=torch.arange(size).reshape(size,1,1)
    storage=SimpleNamespace(training_type='rl',num_envs=1,num_transitions_per_env=size,device='cpu',
        observations=data,privileged_observations=None,has_teacher=False,rnd_state_shape=None)
    for name in ['actions','values','returns','actions_log_prob','advantages','mu','sigma']:setattr(storage,name,data)
    used=size//batches*batches;permutation=np.random.default_rng(42).permutation(used)
    class FixedRng:
        calls=0
        def permutation(self,n):
            if n!=used:raise AssertionError('원본과 순열의 대상 샘플 수가 다릅니다.')
            self.calls+=1;return permutation.copy()
    rng=FixedRng()
    with patch.object(torch,'randperm',return_value=torch.tensor(permutation)) as randperm:
        reference=[batch[0].flatten().tolist() for batch in scope['mini_batch_generator'](storage,batches,epochs)]
    actual=[ids.tolist() for ids in minibatch_indices(size,batches,epochs,rng)]
    return {'samples':size,'batches':batches,'epochs':epochs,'used_samples':used,
        'dropped_tail_samples':size-used,'source_permutation_calls':randperm.call_count,
        'port_permutation_calls':rng.calls,'source_indices':reference,'port_indices':actual,
        'passed':reference==actual and rng.calls==randperm.call_count==1,
        'scope':'동일 순열을 주입한 샘플 순서 대조. NumPy/torch 난수열 동등성을 주장하지 않는다.'}


def main():
    rows=[compare(12,3,3),compare(10,3,3)]
    path=OUTPUTS/'reproduction/ppo_minibatch_contract';path.mkdir(exist_ok=True)
    source=SOURCE.read_bytes();(path/'released-rollout-storage.py.txt').write_bytes(source)
    result={'passed':all(r['passed'] for r in rows),'cases':rows,
        'source_sha256':hashlib.sha256(source).hexdigest(),
        'before_train_sha256':hashlib.sha256((path/'before-train.py.txt').read_bytes()).hexdigest(),
        'after_train_sha256':hashlib.sha256((ROOT/'decplm_mujoco/train.py').read_bytes()).hexdigest(),
        'paper_reproduced':False,
        'remaining':['원본 초기 episode 길이 무작위화는 아직 포트에 적용하지 않았다.',
                     '원본 parent rsl_rl의 timeout/bootstrap·GAE 원본 버전 대조가 필요하다.'],
        'historical_scope':'기존4회 native 학습은 epochs=1·샘플 수가4로 나누어떨어져 이 수정이 batch 분할/재사용을 바꾸지 않는다. 과거 결과를 재생성하거나 변경하지 않았다.'}
    atomic_json(path/'result.json',result);print(json.dumps({'passed':result['passed'],'cases':len(rows)}))
    if not result['passed']:raise RuntimeError('원본 미니배치 순서 대조 실패')


if __name__=='__main__':main()
