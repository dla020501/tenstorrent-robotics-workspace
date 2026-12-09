"""Device-native Gaussian FM noise and logistic-normal time, with counter replay."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from tenstorrent.train_fm import sample_flow_inputs
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/flow_rng_device');root.mkdir(exist_ok=True)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
        'source_sha256':{'tenstorrent/train_fm.py':hashlib.sha256(Path('tenstorrent/train_fm.py').read_bytes()).hexdigest()}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        samples=[];times=[]
        for ordinal in range(128):
            noise,timestep=sample_flow_inputs(device,ordinal)
            samples.append(torch.from_numpy(noise.to_numpy(ttnn.float32)))
            times.append(float(ttnn.to_torch(timestep).reshape(-1)[0]))
        values=torch.cat(samples,dim=2).double()
        report.update(noise_mean=float(values.mean()),noise_std=float(values.std()),time_min=min(times),time_max=max(times))
        assert abs(report['noise_mean'])<0.03 and abs(report['noise_std']-1)<0.03
        assert 0<min(times)<max(times)<1 and len(set(times))==128
        replay=[]
        for ordinal in [0,17,127]:
            noise,timestep=sample_flow_inputs(device,ordinal)
            actual=torch.from_numpy(noise.to_numpy(ttnn.float32))
            exact=torch.equal(actual.view(torch.int32),samples[ordinal].view(torch.int32)) and float(ttnn.to_torch(timestep).reshape(-1)[0])==times[ordinal]
            gaussian=ttnn.randn((1,1,1,1),device,dtype=ttnn.float32,seed=20261105+2*ordinal+1)
            expected=torch.sigmoid(ttnn.to_torch(gaussian))
            torch.testing.assert_close(ttnn.to_torch(timestep),expected,atol=1e-6,rtol=1e-6)
            replay.append(exact)
        assert all(replay)
        report['counter_replay_bitwise_exact']=True;report['logistic_normal_transform_passed']=True;report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
