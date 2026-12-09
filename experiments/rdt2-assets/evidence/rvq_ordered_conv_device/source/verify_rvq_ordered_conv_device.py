"""Native CPU-order convolution: synthetic boundaries and retained strict failure."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import torch.nn.functional as F
import ttnn
from safetensors import safe_open
from tenstorrent.rvq_ordered_conv import conv3
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(17)
    base=Path('/data/s2/minseok/rdt2-assets');root=base/'evidence/rvq_ordered_conv_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/rvq_ordered_conv.py'),Path('tenstorrent/kernels/rvq/ordered_conv.cpp')]
    snapshots=root/'source';snapshots.mkdir(exist_ok=True)
    for p in paths:shutil.copyfile(p,snapshots/p.name)
    trace_path=base/'evidence/rvq_encode_device/trace_first.pt';trace=torch.load(trace_path,weights_only=True,mmap=True)
    name='grip_vqvae.encoder.down_3.downsample.conv';input_name='grip_vqvae.encoder.down_3.block_1'
    with safe_open(base/'rvq/model.safetensors',framework='pt',device='cpu') as stream:
        weight=stream.get_tensor(name+'.weight');bias=stream.get_tensor(name+'.bias')
    paths.extend([trace_path,base/'rvq/model.safetensors'])
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,
        'cpu_original_local_outputs_required':'bitwise exact','production_codec_changed':False,'cases':[],
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    fixtures=[]
    for length,stride,left in [(6,2,0),(3,1,1)]:
        fixtures.append((f'random_{length}',torch.randn(1,32,length),torch.randn(32,32,3),torch.randn(32),stride,left))
    for kind in ['expected','actual']:
        x=trace[kind][input_name].reshape(1,6,2048).transpose(1,2).contiguous()
        fixtures.append((f'recorded_{kind}_input',x,weight,bias,2,0))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        for label,x,w,b,stride,left in fixtures:
            expected=F.conv1d(F.pad(x,(left,1)),w,b,stride=stride).transpose(1,2).contiguous()
            if label=='recorded_expected_input':assert torch.equal(expected.reshape_as(trace['expected'][name]),trace['expected'][name])
            native=[]
            for value in [x.transpose(1,2).reshape(1,1,x.shape[-1],x.shape[1]),
                w.reshape(1,1,w.shape[0],-1),b.reshape(1,1,1,-1)]:
                native.append(ttnn.from_torch(value.contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device))
            report['stage']=label;result.write_text(json.dumps(report,indent=2));begin=time.monotonic()
            output=conv3(*native,stride,left);actual=ttnn.to_torch(output).reshape_as(expected)
            exact=torch.equal(actual.view(torch.uint8),expected.view(torch.uint8))
            record={'name':label,'passed':exact,'bitwise_equal_outputs':int((actual.view(torch.int32)==expected.view(torch.int32)).sum()),
                'output_values':actual.numel(),'maximum_absolute_error':float((actual-expected).abs().max()),
                'dispatch_and_readback_seconds':time.monotonic()-begin}
            if label.startswith('recorded_'):
                record['failed_point_value']=float(actual[0,1,1565])
                record['full_original_cpu_failed_point_value']=float(trace['expected'][name].reshape(1,3,2048)[0,1,1565])
            report['cases'].append(record);result.write_text(json.dumps(report,indent=2));print(json.dumps(record),flush=True)
            assert exact,record
            for tensor in [output,*native]:ttnn.deallocate(tensor)
        report['passed']=True;report['stage']='complete'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
