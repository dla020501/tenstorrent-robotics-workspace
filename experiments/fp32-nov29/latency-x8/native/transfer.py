"""Time single completed copies between preallocated FP32 TILE buffers; wall time includes Python and synchronization."""
import json,sys,time,statistics
from pathlib import Path
import torch,ttnn
from linkcheck import check
torch.set_num_threads(4)
d=ttnn.open_mesh_device(ttnn.MeshShape(1,1),physical_device_ids=[0])
report={'mode':'Preallocated FP32 tile tensors; no type conversion, tilizing, allocation or policy computation within timer. D2H blocks; explicit device synchronization for both paths. Effective payload GB/s.', 'rows':[]}
def host(x):
    return ttnn.from_torch(x,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT)
try:
    report['before']=check()
    for side in (32,512,2048):
        nbytes=side*side*4
        a=torch.arange(side*side,dtype=torch.float32).reshape(side,side)
        b=-a-1
        sources=[host(a),host(b)]
        gpus=[ttnn.to_device(s,d) for s in sources]
        dest_host=host(torch.zeros_like(a));dest_gpu=ttnn.to_device(dest_host,d)
        ttnn.synchronize_device(d)
        for direction in ('h2d','d2h'):
            def transfer(i):
                if direction=='h2d':ttnn.copy_host_to_device_tensor(sources[i%2],dest_gpu)
                else:ttnn.copy_device_to_host_tensor(gpus[i%2],dest_host,True)
                ttnn.synchronize_device(d)
            def value():
                return ttnn.to_torch(dest_gpu if direction=='h2d' else dest_host)
            for idx,ref in enumerate((a,b)):
                transfer(idx);assert torch.equal(value(),ref)
            for i in range(12):transfer(i)
            samples=[]
            for i in range(80):
                start=time.perf_counter_ns();transfer(i);samples.append((time.perf_counter_ns()-start)/1e6)
            assert torch.equal(value(),b)
            p50=statistics.median(samples);s=sorted(samples)
            r={'bytes':nbytes,'direction':direction,'n':len(s),'p50_ms':p50,'p95_ms':s[75]+.05*(s[76]-s[75]),'gb_s':nbytes/p50/1e6,'endpoints_bitwise_checked':True,'samples_ms':samples}
            print(side,direction,p50,r['gb_s'],flush=True);report['rows'].append(r)
    report['after']=check()
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2))
finally:ttnn.close_mesh_device(d)
