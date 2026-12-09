"""기록된 실제 관측에서 CPU/NPU 출력을 대조한다. 닫힌 루프 궤적 차이와 분리한다."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from ..paths import HIGH_CHECKPOINT,LOW_EXPORTED
from ..policy import load_policy,load_locomotion
from ..report import atomic_json
from ..backend import Backend


def verify(directories,output,replay_backend=None,device_id=0,batch_size=16):
    torch.set_num_threads(1);models={'actor':load_policy().actor,'lower':load_locomotion()};rows=[]
    for directory in directories:
        io=np.load(directory/'policy_io.npz');case=json.loads((directory/'result.json').read_text())
        row={'directory':str(directory),'backend':case['backend'],'seed':case['seed'],
             'recorded_file_sha256':hashlib.sha256((directory/'policy_io.npz').read_bytes()).hexdigest(),'networks':{}}
        for name,width,outdim in [('actor',52,9),('lower',45,12)]:
            inputs=io[name+'_inputs'].reshape(-1,width);actual=io[name+'_outputs'].reshape(-1,outdim)
            # 실제 제어와 같은 batch=2 기준 및 큰 batch 기준을 모두 보존한다.
            for batch in [2,32]:
                with torch.no_grad():expected=np.concatenate([models[name](torch.from_numpy(inputs[i:i+batch])).numpy() for i in range(0,len(inputs),batch)])
                difference=np.abs(actual-expected);flat=int(difference.argmax())
                row['networks'][f'{name}_cpu_batch_{batch}']={'max_abs_error':float(difference.max()),
                    'rms_abs_error':float(np.sqrt(np.mean(difference**2))),
                    'worst_coordinate':[int(v) for v in np.unravel_index(flat,difference.shape)],
                    'passed':bool(np.allclose(actual,expected,atol=1e-4,rtol=1e-4))}
        rows.append(row)
    report={'cases':rows,'passed':all(n['passed'] for r in rows for n in r['networks'].values()),
            'tolerance':{'atol':1e-4,'rtol':1e-4},'checkpoint_sha256':hashlib.sha256(HIGH_CHECKPOINT.read_bytes()).hexdigest(),
            'locomotion_sha256':hashlib.sha256(LOW_EXPORTED.read_bytes()).hexdigest(),
            'scope':'같은 실제 관측에 대한 추론 출력 대조. 궤적 동등성·학습 정합성·논문 성능 재현은 별도다.'}
    if replay_backend is not None:
        backend=Backend(replay_backend,device_id)
        try:
            replay_models={'actor':backend.prepare(load_policy()).actor,'lower':backend.prepare(load_locomotion())}
            io=np.load(directories[0]/'policy_io.npz');replay={}
            for name,width,outdim in [('actor',52,9),('lower',45,12)]:
                inputs=io[name+'_inputs'].reshape(-1,width);actual=[];expected=[]
                for i in range(0,len(inputs),batch_size):
                    count=min(batch_size,len(inputs)-i);padded=np.zeros((batch_size,width),np.float32)
                    padded[:count]=inputs[i:i+count]
                    actual.append(backend.predict(replay_models[name],torch.from_numpy(padded)).numpy()[:count])
                with torch.no_grad():
                    expected=np.concatenate([models[name](torch.from_numpy(inputs[i:i+2])).numpy() for i in range(0,len(inputs),2)])
                actual=np.concatenate(actual);delta=np.abs(actual-expected)
                replay[name]={'max_abs_error':float(delta.max()),'rms_abs_error':float(np.sqrt(np.mean(delta**2))),
                              'passed':bool(np.allclose(actual,expected,atol=1e-4,rtol=1e-4)),
                              'parameter_devices':{n:str(p.device) for n,p in replay_models[name].named_parameters()}}
            report['replay']={'batch_size':batch_size,'backend':replay_backend,'device_id':device_id,
                              'networks':replay,'statistics':backend.statistics()}
            report['passed']&=all(r['passed'] for r in replay.values()) and not any(backend.statistics()['xla_cpu_fallback_counters'].values())
        finally:backend.close()
    atomic_json(output,report)
    print(json.dumps({'passed':report['passed'],'cases':[(r['backend'],max(n['max_abs_error'] for n in r['networks'].values())) for r in rows]},ensure_ascii=False))
    if not report['passed']:raise RuntimeError('실제 관측 정책 출력 대조 실패')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories',nargs='+',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--replay-backend',choices=['cpu','ttnn','tt-xla'])
    parser.add_argument('--device-id',type=int,default=0);parser.add_argument('--batch-size',type=int,default=16)
    args=parser.parse_args();verify(args.directories,args.output,args.replay_backend,args.device_id,args.batch_size)


if __name__=='__main__':main()
