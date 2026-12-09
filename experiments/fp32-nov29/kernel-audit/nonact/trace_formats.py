from pathlib import Path
import hashlib,json,re
root=Path(__file__).resolve().parent
tt_src=Path('/opt/venvs/forge/lib/python3.12/site-packages/pjrt_plugin_tt/tt-metal')
header=tt_src/'tt_metal/hw/inc/internal/tt-1xx/blackhole/tensix_types.h'
soft=tt_src/'ttnn/cpp/ttnn/operations/normalization/softmax/device/kernels/attention/compute/softmax.cpp'
def source(f,pattern):
    return {'path':str(f.relative_to(tt_src)),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
            'lines':[f'{i}: {l.strip()}' for i,l in enumerate(f.read_text().splitlines(),1) if re.search(pattern,l)]}
r={'format_enum':source(header,r'^\s*(Float32|Tf32|Invalid|Float16_b)\s*='),
   'softmax_slots':source(soft,r'constexpr auto (cb_mask_padded|cb_in0) ='),
   'cases_share_compiler_cache':True,'generated':[]}
for p in sorted((root/'cache').glob('*/kernels/*/*/chlkc_descriptors.h')):
    kernel=p.parent.parent.name
    if kernel not in ('softmax','bmm_large_block_zm_fused_bias_activation','batch_norm_sfpu_kernel','running_statistics_sfpu_kernel'):continue
    t=p.read_text()
    get=lambda pat: re.search(pat,t)[1]
    def slots(which):
        values=list(map(int,get(which+r'\[64\] = \{\s*([^}]*)').strip().split(',')))
        return {str(i):v for i,v in enumerate(values) if v!=255}
    r['generated'].append({'kernel':kernel,'build_id':p.parent.name,'descriptor_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'defines':(p.parent/'defines_generated.h').read_text().splitlines(),'approx':get(r'APPROX = (\w+)'),'fidelity':int(get(r'MATH_FIDELITY[^\n]+?\((\d+)\)')),'unpack_source_by_slot':slots('unpack_src_format'),'unpack_destination_by_slot':slots('unpack_dst_format')})
(root/'kernel-formats.json').write_text(json.dumps(r,indent=2))
