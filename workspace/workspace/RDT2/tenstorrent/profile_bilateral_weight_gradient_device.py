"""MLP weight-VJP host/device timing attribution; not an accuracy oracle.

The single staged program delimits each baseline/staged pair in the runtime-ID
stream. Only the existing PCI-5 fast-dispatch profiler is observed.
"""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER',None)

import torch
import ttnn
from tenstorrent.staged_bilateral_matmul import matmul
from tenstorrent.split_high_product import matmul as qualified_matmul
from tenstorrent.verify_fusion_device import device_handles


class RealtimeRecords:
    def __init__(self):
        self.rows=[];self.dropped=0;self.lock=threading.Lock()

    def __call__(self,batch):
        with self.lock:
            self.dropped+=batch.dropped
            for record in batch.records:
                self.rows.append({'runtime_id':record.runtime_id,'chip_id':record.chip_id,
                    'start_timestamp':record.start_timestamp,'end_timestamp':record.end_timestamp,
                    'frequency':record.frequency,'kernel_sources':list(record.kernel_sources),
                    'device_seconds':(record.end_timestamp-record.start_timestamp)/record.frequency*1e-9})


def main(direction='dw'):
    torch.set_num_threads(4);torch.manual_seed(416448)
    assert direction in ('dw','down_forward','up_dx','up_forward')
    if direction=='dw':ashape,bshape,ta,tb,bdtype=(448,18944),(448,3584),True,False,torch.float32
    elif direction=='down_forward':ashape,bshape,ta,tb,bdtype=(448,18944),(3584,18944),False,True,torch.bfloat16
    elif direction=='up_dx':ashape,bshape,ta,tb,bdtype=(448,18944),(18944,3584),False,False,torch.bfloat16
    else:ashape,bshape,ta,tb,bdtype=(448,3584),(18944,3584),False,True,torch.bfloat16
    root=Path('/data/s2/minseok/rdt2-assets/evidence')/('bilateral_weight_gradient_profile' if direction=='dw' else 'bilateral_projection_profile_'+direction);root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/staged_bilateral_matmul.py'),Path('tenstorrent/split_high_product.py'),
        Path('tenstorrent/split_matmul.py'),*sorted(Path('tenstorrent/kernels/staged_bilateral_matmul').glob('*.cpp'))]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'watcher_enabled':False,
        'direction':direction,'geometry':{'first':ashape,'second':bshape,'transpose_first':ta,'transpose_second':tb,'second_dtype':str(bdtype)},'source_sha256':{
            str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'host_seconds':{'production':[],'staged':[]},'stage':'opening device'}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    records=RealtimeRecords();handle=ttnn.device.RegisterProgramRealtimeProfilerCallback(records)
    try:
        assert device_handles()==[5]
        report['realtime_profiler_active']=ttnn.device.IsProgramRealtimeProfilerActive()
        a=ttnn.from_torch(torch.randn(1,1,*ashape)/64,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        b=ttnn.from_torch(torch.randn(1,1,*bshape).to(bdtype),dtype=ttnn.bfloat16 if bdtype==torch.bfloat16 else ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        warm=matmul(a,b,ta,tb);ttnn.synchronize_device(device);ttnn.deallocate(warm)
        for repeat in range(4):
            report['stage']=f'paired projection {repeat}';result.write_text(json.dumps(report,indent=2))
            for name in ['production','staged']:
                ttnn.synchronize_device(device);start=time.monotonic()
                output=matmul(a,b,ta,tb) if name=='staged' else qualified_matmul(ttnn.transpose(a,-1,-2) if ta else a,ttnn.transpose(b,-1,-2) if tb else b)
                ttnn.synchronize_device(device);report['host_seconds'][name].append(time.monotonic()-start)
                ttnn.deallocate(output)
        report['stage']='closing device to drain profiler';result.write_text(json.dumps(report,indent=2))
    finally:
        ttnn.close_mesh_device(device)
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
    report['dropped_records']=records.dropped;report['programs']=sorted(records.rows,key=lambda r:r['runtime_id'])
    staged=[r for r in report['programs'] if any('/staged_bilateral_matmul/' in str(s) for s in r['kernel_sources'])]
    report['staged_program_count']=len(staged)
    if report['realtime_profiler_active'] and not records.dropped:
        assert len(staged)==5,len(staged)
        groups=[]
        for repeat,(previous,current) in enumerate(zip(staged,staged[1:])):
            baseline=[r for r in report['programs'] if previous['runtime_id']<r['runtime_id']<current['runtime_id']]
            groups.append({'repeat':repeat,'timed':repeat>0,'production_program_count':len(baseline),
                'production_device_sum_seconds':sum(r['device_seconds'] for r in baseline),
                'staged_device_seconds':current['device_seconds'],
                'production_host_seconds':report['host_seconds']['production'][repeat],
                'staged_host_seconds':report['host_seconds']['staged'][repeat]})
        report['paired_programs']=groups
    report.update(passed=True,stage='host/device timing diagnostic complete')
    result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256','programs']},indent=2))


if __name__=='__main__':main()
