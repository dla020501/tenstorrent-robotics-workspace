"""Separate v0.82 device-only measurement using official real-time profiler callback and hardware timestamps."""
import json,os,time,csv
from pathlib import Path
import torch,ttnn,numpy as np
from bench import data,put,tt_att
root=Path(__file__).parent
device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
records=[];status={}
try:
 for length in (64,256,1024,2048):
    x=put(data(length),device);ttnn.synchronize_device(device)
    for i in range(12):y=tt_att(x);ttnn.synchronize_device(device)
    batch=[];dropped=[]
    def on_record(message):
        dropped.append(int(message.dropped))
        for row in message.records:
            begin,end,frequency=int(row.start_timestamp),int(row.end_timestamp),float(row.frequency)
            batch.append(dict(sequence=length,runtime_id=int(row.runtime_id),chip_id=int(row.chip_id),start_cycle=begin,end_cycle=end,frequency_ghz=frequency,duration_ns=(end-begin)/frequency if frequency else None,kernel_sources=[str(s) for s in row.kernel_sources]))
    handle=ttnn.device.RegisterProgramRealtimeProfilerCallback(on_record)
    try:
        for i in range(64):
            ttnn.synchronize_device(device);y=tt_att(x);ttnn.synchronize_device(device)
        deadline=time.monotonic()+2
        while len(batch)<64 and time.monotonic()<deadline:time.sleep(.01)
    finally:ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
    records+=batch
    status[str(length)]=dict(received=len(batch),dropped=sum(dropped));print(length,status[str(length)],flush=True)
finally:
 ttnn.close_mesh_device(device)
 (root/'realtime.json').write_text(json.dumps(dict(status=status,records=records),indent=2,allow_nan=False))
