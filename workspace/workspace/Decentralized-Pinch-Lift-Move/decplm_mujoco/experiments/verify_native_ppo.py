"""보존한 실제 PhysX rollout에서 체크포인트 Adam의 CPU/NPU update를 같은 허용치로 대조한다."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import torch
from ..backend import Backend
from ..evaluation_batches import batch_records
from ..paths import OUTPUTS,HIGH_CHECKPOINT,ROOT
from ..policy import load_policy
from ..training_init import build_optimizer
from ..train import ppo_loss,cpu_tree
from ..npu_math import clip_grad_norm_npu
from ..report import Reporter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=OUTPUTS/'reproduction/native_ppo_reference')
    parser.add_argument('--backend',choices=['cpu','ttnn','tt-xla'],default='cpu')
    parser.add_argument('--device-id',type=int,default=0);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    if args.output.exists():parser.error('기존 대조 결과를 덮어쓰지 않습니다. 새 output을 지정하세요.')
    lock=None;backend=None;reporter=None
    try:
        if args.backend!='cpu':
            for row in batch_records():
                if row['status']=='running' and row['backend']!='cpu' and row['device_id']==args.device_id:
                    parser.error(f'NPU {args.device_id}번은 {row["id"]} 평가에서 사용 중입니다.')
            lock=(OUTPUTS/f'chip-{args.device_id}.lock').open('a')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=torch.load(args.reference/'rollout.pt',map_location='cpu',weights_only=True)
        expected=torch.load(args.reference/'cpu_update.pt',map_location='cpu',weights_only=True)
        if hashlib.sha256(HIGH_CHECKPOINT.read_bytes()).hexdigest()!=data['source_checkpoint_sha256']:
            raise RuntimeError('실제 rollout과 현재 원본 체크포인트 SHA가 다릅니다.')
        reporter=Reporter(args.output,'native_ppo_parity',args.backend)
        reporter.progress('실제 PhysX rollout의 체크포인트 PPO 수치 대조 준비')
        backend=Backend(args.backend,args.device_id);policy=backend.prepare(load_policy())
        optimizer,initialization=build_optimizer(policy)
        fields=['obs','critic','actions','logprob','value','returns','advantage']
        batch=tuple(backend.tensor(data['rollout'][name]) for name in fields)
        optimizer.zero_grad(set_to_none=True);loss,_=ppo_loss(policy,batch);loss.backward();backend.sync()
        raw={name:p.grad.detach().cpu().clone() for name,p in policy.named_parameters()}
        norm=clip_grad_norm_npu(policy.parameters(),1.,backend.sync) if args.backend=='tt-xla' else torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
        clipped={name:p.grad.detach().cpu().clone() for name,p in policy.named_parameters()}
        optimizer.step();backend.sync()
        actual=cpu_tree(policy.state_dict());rows=[]
        for name,value in actual.items():
            rows.append({'parameter':name,'updated_parameter_max_abs_error':float((value-expected['model_state_dict'][name]).abs().max()),
                'raw_gradient_max_abs_error':float((raw[name]-expected['raw_gradients'][name]).abs().max()),
                'clipped_gradient_max_abs_error':float((clipped[name]-expected['clipped_gradients'][name]).abs().max())})
        # 동일 gradient·동일 체크포인트 moment의 Adam을 CPU에서 따로 대조한다.
        isolated=load_policy();isolated_optimizer,_=build_optimizer(isolated)
        for name,p in isolated.named_parameters():p.grad=clipped[name]
        isolated_optimizer.step()
        same_gradient=max(float((value-isolated.state_dict()[name]).abs().max()) for name,value in actual.items())
        loss_error=abs(float(loss.detach().cpu())-float(expected['source_loss']))
        finite=all(bool(torch.isfinite(v).all()) for v in actual.values()) and all(bool(torch.isfinite(v).all()) for v in raw.values())
        proof=backend.execution_proof(policy,optimizer)
        proof['host_work']=['보존된 PhysX rollout 로드','GAE·관측·보상은 기존 CPU 수집 단계',
            '검증용 CPU 기준 비교','기록·체크포인트 입출력','Adam step counter']
        device_passed=(args.backend!='tt-xla' or proof['all_learning_tensors_on_npu']) and not any(proof['cpu_fallback_counters'].values())
        if args.backend=='ttnn':
            calls=backend.statistics()['ttnn_linear_calls']
            device_passed=device_passed and all(calls.get(name,0)>0 for name in ['forward','backward_input','backward_weight'])
        passed=finite and device_passed and loss_error<=1e-4 and all(r['updated_parameter_max_abs_error']<=1e-4 and r['clipped_gradient_max_abs_error']<=3e-4 for r in rows)
        torch.save({'model_state_dict':actual,'optimizer_state_dict':cpu_tree(optimizer.state_dict()),'raw_gradients':raw,'clipped_gradients':clipped},args.output/'update.pt')
        result={'passed':passed,'initialization':initialization,'loss_abs_error':loss_error,
            'cpu_loss':float(expected['source_loss']),'actual_loss':float(loss.detach().cpu()),
            'gradient_norm':float(norm.detach().cpu()),'parameters':rows,'adam_same_gradient_max_abs_error':same_gradient,
            'tolerances':{'loss_atol':1e-4,'clipped_gradient_atol':3e-4,'updated_parameter_atol':1e-4},
            'rollout_sha256':hashlib.sha256((args.reference/'rollout.pt').read_bytes()).hexdigest(),
            'implementation_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                for name in ['decplm_mujoco/train.py','decplm_mujoco/training_init.py','decplm_mujoco/backend.py',
                             'decplm_mujoco/npu_math.py','decplm_mujoco/experiments/verify_native_ppo.py']},
            'source_checkpoint_sha256':data['source_checkpoint_sha256'],'inference_and_training_proof':proof,
            'backend_statistics':backend.statistics(),'paper_reproduced':False,'exact_bitwise_parity_claimed':False,
            'scope':'실제 native rollout 48개 샘플·체크포인트 Adam의 단일 update. 기존 fresh Adam 1e-3 stress 검사 및 장기 학습·논문 성능은 별도다.'}
        reporter.finish(result,'completed' if passed else 'failed')
        if not passed:raise RuntimeError('실제 PhysX rollout 기반 체크포인트 PPO 수치 대조 실패')
    except BaseException as error:
        if reporter is not None and not (args.output/'result.json').is_file():
            reporter.finish({'passed':False,'error_type':type(error).__name__,'error':str(error),
                             'paper_reproduced':False},'failed')
        raise
    finally:
        if backend is not None:backend.close()
        if lock is not None:lock.close()


if __name__=='__main__':main()
