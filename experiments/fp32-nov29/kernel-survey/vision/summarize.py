from pathlib import Path
from urllib.request import urlopen
import csv,json,zipfile,hashlib
root=Path(__file__).resolve().parent
cases=[]
for p in sorted((root/'cases').glob('*/result.json')):
    r=json.loads(p.read_text())
    assert r['stage']=='complete' and (p.parent/'exitcode.txt').read_text().strip()=='0'
    cases.append(r)
assert len(cases)==9
native=json.loads((root/'native.json').read_text()); assert len(native['rows'])==7
def github(repo,ref,path,lines):
    return 'https://github.com/'+repo+'/blob/'+ref+'/'+path+'#L'+lines
grid='ttnn/cpp/ttnn/operations/pool/grid_sample/device/grid_sample_device_operation.cpp'
xla='torch_xla/csrc/aten_xla_type.cpp'
grid_inst='44d66500520fda9f2c7060c0f6b41ec48f7ab37e'
grid_cur='b8af3ccc3fc5c1b851c1b37bb50d1d18c6e34f56'
xla_inst='56f8e61f32e1218b167ab08ab4015e2baaadf3b1'
xla_cur='1e110020e22b2c342a083c64fbc376f333fd1fbf'
sources={
 'dream_vla_augmentation':github('Zhangwenyao1/DreamVLA','2318020723b774f928bd328d807bae8f14b3b9f4','utils/data_utils.py','326-L354'),
 'rlinf_value_model_rotation':github('RLinf/RLinf','3b98d93b0c8be5bb8764935c7e9d04cfa2658d62','rlinf/models/embodiment/value_model/value_common/image_text_processing.py','343-L353'),
 'lerobot_resize':github('huggingface/lerobot','c5a8bed13f67c192f84d2b00e8429afd85745e1a','src/lerobot/policies/common/vla_utils.py','180-L186'),
 'roi_align_dispatch':github('pytorch/vision','336d36e8db990a905498c73933e35231876e28bc','torchvision/ops/roi_align.py','249-L260'),
 'xla_fallback_metrics_and_cpu_call':github('pytorch/xla',xla_inst,'torch_xla/csrc/aten_fallback.cpp','425-L461'),
 'bilinear_resize_backward_installed':github('pytorch/xla',xla_inst,xla,'3734-L3750'),
 'nearest_resize_backward_installed':github('pytorch/xla',xla_inst,xla,'3789-L3807'),
 'ttnn_grid_rank_check_installed':github('tenstorrent/tt-metal',grid_inst,grid,'34-L44'),
 'ttnn_grid_checks_installed':github('tenstorrent/tt-metal',grid_inst,grid,'92-L141'),
 'ttnn_grid_checks_upstream_at_inspection':github('tenstorrent/tt-metal',grid_cur,grid,'93-L142'),
 'bilinear_resize_backward_upstream_at_inspection':github('pytorch/xla',xla_cur,xla,'3990-L4006'),
 'nearest_resize_backward_upstream_at_inspection':github('pytorch/xla',xla_cur,xla,'4045-L4062'),
 'ttnn_grid_current_docs':'https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.grid_sample.html'}
def raw(repo,pin,path):
    return urlopen(f'https://raw.githubusercontent.com/{repo}/{pin}/{path}',timeout=12).read()
comparison={}
for repo,path,pins in [('tenstorrent/tt-metal',grid,[grid_inst,grid_cur]),('pytorch/xla',xla,[xla_inst,xla_cur])]:
    comparison[repo]={}
    for pin in pins:
        data=raw(repo,pin,path)
        lines=data.decode().splitlines()
        if repo=='tenstorrent/tt-metal':
            tokens=('Only zeros padding','Input tensor last dimension must be divisible by TILE_WIDTH','use_precomputed_grid = false is not supported','Input tensor must be 4D')
            evidence={token:[i for i,l in enumerate(lines,1) if token in l] for token in tokens}
            if pin==grid_inst:
                installed=Path('/data/s2/minseok/vla-jepa/bundle-runtime/opt/tt-metal')/path
                assert installed.read_bytes()==data
        else:
            evidence={}
            for op in ('upsample_bilinear2d_backward','upsample_nearest2d_backward'):
                start=next(i for i,l in enumerate(lines,1) if 'XLANativeFunctions::'+op+'(' in l)
                evidence[op]=[i for i,l in enumerate(lines[start-1:start+25],start) if 'CheckTpuDevice' in l or 'call_fallback_fn' in l]
        comparison[repo][pin]={'path':path,'sha256':hashlib.sha256(data).hexdigest(),'matching_lines':evidence}
        assert all(evidence.values())
index={'scope':'Nine Torch-XLA operator cases plus seven direct TTNN grid forward variants. The CPU and Blackhole receive identical tensor values for each route. A successful call with a recorded CPU fallback is identified explicitly. No model retraining or rollout.','pytorch_xla_cases':cases,'native_ttnn_grid':native,'sources':sources,'verified_source_comparison':comparison}
(root/'results.json').write_text(json.dumps(index,indent=2))
with (root/'vision-cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['경로','연산·조건','순전파','역전파','CPU 기준 출력 개수','순전파 MAE','순전파 최대오차','원시 결과'])
 for r in cases:
    fwd=', '.join(r['forward_cpu_fallback']) or '장치 연산'
    back=', '.join(set(r['cumulative_cpu_fallback'])-set(r['forward_cpu_fallback'])) or '장치 연산'
    w.writerow(['Torch-XLA',r['case'],fwd,back,r['cpu_forward']['elements'],r['forward_error']['mae'],r['forward_error']['max'],'cases/'+r['case']+'/result.json'])
 for k,r in native['rows'].items():
    if r['status']=='exception':
        m=r['message'].partition('info:')[2].strip().splitlines()[0]
    else:m='장치 연산'
    w.writerow(['TTNN',k,m,'미측정',r['cpu_output_elements'],r.get('mae',''),r.get('max',''),'native.json'])
files=[root/n for n in ('results.json','native.json','vision-cases.csv','probe.py','native.py','summarize.py','run.sh','run-native.sh')]
for pattern in ('*/result.json','*/run.log','*/exitcode.txt','*/*.mlir','*/generated/watcher/kernel_names.txt'):
    files.extend(sorted((root/'cases').glob(pattern)))
with zipfile.ZipFile(root/'vision-evidence.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for p in files:z.write(p,p.relative_to(root))
with zipfile.ZipFile(root/'vision-evidence.zip') as z: assert z.testzip() is None; print(len(z.namelist()),(root/'vision-evidence.zip').stat().st_size)
