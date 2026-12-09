import json,os,sys
from pathlib import Path
from importlib.metadata import version
import torch,ttnn
import torch.nn.functional as F
root=Path(__file__).resolve().parent
os.environ['OMP_NUM_THREADS']='1'
torch.set_num_threads(1)
g=torch.Generator().manual_seed(217)
img=torch.rand(1,3,32,32,generator=g)
src=F.pad(img,(4,4,4,4),'replicate')
v=torch.linspace(-1+1/40,1-1/40,40)[:32]
coords=torch.stack((v[None,:].expand(32,-1),v[:,None].expand(-1,32)),-1).unsqueeze(0)
grid=coords+torch.tensor([2.,5.]).view(1,1,1,2)*2/40
padded=F.pad(src.permute(0,2,3,1),(0,29)).contiguous()
vol=torch.rand(1,2,8,12,16,generator=g)
volgrid=torch.rand(1,4,6,8,3,generator=g)*2-1
report={'seed':217,'selector':os.environ['TT_VISIBLE_DEVICES'],'ttnn_version':version('ttnn'),'torch':torch.__version__,'scope':'Direct TTNN grid_sample forward with paired FP32 CPU. Dream-style synthetic input 32x32 RGB, 4-pixel replicate padding, integer shift (2,5). Device inputs NHWC. Manual channel padding explicit.','rows':{}}
file=root/'native.json'
def save():file.write_text(json.dumps(report,indent=2,allow_nan=False))
def make(x,dev=None):return ttnn.from_torch(x,dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,**({'device':dev} if dev else {}))
device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
report['device_fds']=sorted({str(p.resolve()) for p in Path('/proc/self/fd').iterdir() if 'tenstorrent' in str(p.resolve())})
try:
 for case in ('rgb-direct','rgb-padded','border','reflection','nearest-direct','nearest-precomputed','volume-3d'):
    row=report['rows'][case]={};save()
    try:
        mode='nearest' if case.startswith('nearest') else 'bilinear'
        padding=case if case in ('border','reflection') else 'zeros'
        x=src.permute(0,2,3,1).contiguous() if case=='rgb-direct' else padded
        coords=grid
        ref=F.grid_sample(src,coords,mode=mode,padding_mode=padding,align_corners=False)
        if case=='volume-3d':
            x=F.pad(vol.permute(0,2,3,4,1),(0,30)).contiguous()
            coords=volgrid
            ref=F.grid_sample(vol,coords,mode=mode,padding_mode=padding,align_corners=False)
        row.update(input_shape=list(x.shape),grid_shape=list(coords.shape),cpu_output_elements=ref.numel(),cpu_finite=int(ref.isfinite().sum()),cpu_abs_mean=float(ref.abs().mean()))
        data=make(x,device)
        row['padded_input_shape']=list(data.padded_shape)
        if case=='nearest-precomputed':
            prepared=ttnn.prepare_grid_sample_grid(make(coords),ttnn.Shape(list(x.shape)),mode=mode,padding_mode=padding,align_corners=False,output_dtype=ttnn.bfloat16)
            row['prepared_grid_dtype']=str(prepared.dtype)
            c=ttnn.to_device(prepared,device)
        else:c=make(coords,device)
        y=ttnn.grid_sample(data,c,mode=mode,padding_mode=padding,align_corners=False,use_precomputed_grid=case=='nearest-precomputed')
        cpu=ttnn.to_torch(y)
        values=cpu[...,:3].permute(0,3,1,2).contiguous() if cpu.ndim==4 else cpu[...,:2].permute(0,4,1,2,3)
        d=(values-ref).abs();row.update(status='device_executed',dtype=str(y.dtype),elements=d.numel(),finite=int(values.isfinite().sum()),mae=float(d.mean()),max=float(d.max()),exact=int((d==0).sum()))
    except Exception as e:
        row.update(status='exception',exception=type(e).__name__,message=str(e).split('backtrace')[0][:3500])
    print(case,row,flush=True);save()
finally:ttnn.close_mesh_device(device)
