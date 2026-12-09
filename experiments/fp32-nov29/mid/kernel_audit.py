"""Record kernels actually registered by this Metal process and their compiled LLK descriptors."""
import hashlib,re,shutil
from collections import Counter
from pathlib import Path
import yaml,json
def audit(root,tag):
    src=root/'generated/inspector'
    out=root/'logs'/('kernels-'+tag)
    out.mkdir(exist_ok=True)
    for n in ('kernels.yaml','startup.yaml','mesh_devices_log.yaml'):
        shutil.copy2(src/n,out/n)
    kernels=[item['kernel'] for item in yaml.safe_load((out/'kernels.yaml').read_text())]
    ids={}
    for row in kernels:
        path=Path(row['path'])
        desc=path/'chlkc_descriptors.h';defines=path/'defines_generated.h'
        if str(path) in ids or not desc.exists():continue
        s=desc.read_text();d=defines.read_text() if defines.exists() else ''
        arrays={}
        for name in ('unpack_src_format','unpack_dst_format','pack_src_format','pack_dst_format'):
            mo=re.search(name+r'\[64\]\s*=\s*\{([^}]+)\}',s)
            if mo:
                nums=[int(x) for x in mo[1].strip().split(',')]
                arrays[name]={i:fmt for i,fmt in enumerate(nums) if fmt!=255}
        other=dict(math_fidelity=list(set(re.findall(r'MathFidelity>\((\d+)\)',s))),
                   approx=list(set(re.findall(r'bool APPROX = (\w+)',s))))
        ids[str(path)]=dict(name=row['name'],source=row['source'],format_cb=arrays,**other,
          defines=d.splitlines(),sha256_descriptor=hashlib.sha256(desc.read_bytes()).hexdigest())
    result=dict(registered_names=dict(Counter(k['name'] for k in kernels)),unique_compute_descriptors=list(ids.values()),
       format_map='0=FP32 4=TF32 5=BF16 8=Int32 24=UInt32 255=invalid, per tt_metal/api/tt-metalium/tt_backend_api_types.hpp',
       note='Header arrays describe all configured circular buffers including unused/internal entries. A dtype declaration alone does not establish arithmetic precision. See the numerical low-bit test and separate StableHLO.')
    (out/'descriptor-index.json').write_text(json.dumps(result,indent=2))
