"""사전학습 정책을 이어 학습할 때 optimizer와 학습률을 명시적으로 초기화한다."""
from pathlib import Path
import torch
from .paths import HIGH_CHECKPOINT


def build_optimizer(policy,checkpoint=None,mode='checkpoint',learning_rate=None):
    source=Path(checkpoint or HIGH_CHECKPOINT)
    payload=torch.load(source,map_location='cpu',weights_only=True)
    saved=payload.get('optimizer_state_dict')
    saved_lr=saved['param_groups'][0]['lr'] if saved else None
    effective_lr=learning_rate if learning_rate is not None else saved_lr
    if effective_lr is None:raise ValueError('체크포인트 학습률이 없습니다. --learning-rate를 명시하세요.')
    if effective_lr<=0:raise ValueError('학습률은 양수여야 합니다.')
    optimizer=torch.optim.Adam(policy.parameters(),lr=effective_lr)
    if mode=='checkpoint':
        if not saved:raise ValueError('optimizer 상태가 없습니다. 의도적인 초기화에는 --optimizer-mode fresh를 사용하세요.')
        optimizer.load_state_dict(saved)
        for group in optimizer.param_groups:group['lr']=effective_lr
        for parameter,state in optimizer.state.items():
            for name in ['exp_avg','exp_avg_sq']:
                if state[name].shape!=parameter.shape:raise ValueError('optimizer와 정책 파라미터 크기가 다릅니다.')
    elif mode!='fresh':raise ValueError(f'알 수 없는 optimizer mode: {mode}')
    return optimizer,{'mode':mode,'source_checkpoint':str(source),'source_iteration':payload.get('iter'),
                      'checkpoint_learning_rate':saved_lr,'initial_learning_rate':effective_lr,
                      'optimizer_state_restored':mode=='checkpoint',
                      'environment_rng_restored':False,'scope':'정책/optimizer만 복원하며 시뮬레이터·난수열의 정확한 resume은 아닙니다.'}
