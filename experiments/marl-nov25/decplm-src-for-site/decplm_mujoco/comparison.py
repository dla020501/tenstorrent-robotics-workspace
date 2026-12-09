"""두 x8 장치에서 같은 조건으로 하이브리드와 전체 NPU 학습을 비교한다."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
from .paths import OUTPUTS, HIGH_CHECKPOINT
from .job_runtime import spawn_job,finish_job,now
from .report import atomic_json


def hardware_devices():
    """장치 노드와 실제 PCIe 연결 폭을 sysfs에서 읽는다."""
    rows=[]
    for node in Path('/sys/class/tenstorrent').glob('tenstorrent!*'):
        pci=node.resolve().parent.parent
        try:
            rows.append({'device_id':int(node.name.split('!')[-1]),'pci_bdf':pci.name,
                         'current_link_width':int((pci/'current_link_width').read_text()),
                         'max_link_width':int((pci/'max_link_width').read_text())})
        except (OSError,ValueError):continue
    return sorted(rows,key=lambda r:r['device_id'])


def comparison_records():
    rows=[]
    for path in sorted((OUTPUTS/'comparisons').glob('*/comparison.json'),reverse=True):
        try: row=json.loads(path.read_text())
        except (OSError,ValueError):continue
        if row.get('status')=='running':
            try: os.kill(row['pid'],0)
            except (ProcessLookupError,KeyError): row['status']='interrupted'
        rows.append(row)
    return rows


def run_comparison(path):
    path=Path(path);record=json.loads(path.read_text());handles=[];stopping=False
    def stop(signum,frame):
        nonlocal stopping
        stopping=True
        for h in handles:
            if h[0].poll() is None:
                try:os.killpg(h[0].pid,signal.SIGINT)
                except ProcessLookupError:pass
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    record.update(status='running',pid=os.getpid(),started_at=now())
    record['initial_checkpoint_sha256']=hashlib.sha256(HIGH_CHECKPOINT.read_bytes()).hexdigest()
    record['hardware']=hardware_devices()
    atomic_json(path,record)
    config=record['config']
    try:
        # 평가도 두 장치에서 동시에 진행한다. 하나가 실패하면 학습 단계로 넘어가지 않는다.
        for phase,kind in [('baseline','eval'),('training','train')]:
            if stopping:break
            record['phase']=phase;handles=[]
            for lane in record['lanes']:
                request={**config,'kind':kind,'backend':lane['backend'],'device_id':lane['device_id'],
                         'num_envs':1 if kind=='eval' else config['num_envs'],'steps':config['eval_steps']}
                handle=spawn_job(request,comparison_id=record['id']);handles.append(handle)
                lane[phase+'_job_id']=handle[2]['id']
                atomic_json(path,record)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(finish_job,h) for h in handles]
                results=[]
                for future in concurrent.futures.as_completed(futures):
                    result=future.result();results.append(result)
                    if not stopping and result['status']!='completed':
                        stop(None,None)
                        raise RuntimeError(f'{phase}: 비교 실행 중 실패한 작업이 있습니다. 각 로그를 확인하세요.')
            if stopping:break
        record.update(status='stopped' if stopping else 'completed',phase='stopped' if stopping else 'completed')
    except Exception as error:
        record.update(status='failed',error=str(error))
        stop(None,None)
        for handle in handles:
            if handle[0].poll() is None:finish_job(handle)
    finally:
        record['finished_at']=now();atomic_json(path,record)


if __name__=='__main__':run_comparison(sys.argv[1])
