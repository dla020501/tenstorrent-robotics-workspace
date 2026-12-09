"""Hash official pinned source artifacts and record public hyperlinks with the relevant lines."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,requests
root=Path(__file__).parent
revisions={'main':'b8af3ccc3fc5c1b851c1b37bb50d1d18c6e34f56','release_082':'bfc3f70fd49af2cbdc7d8263ad288daaf6eed049','wheel_079_tag':'de546d3b146758714d900f11b218c8f9c805f410','bundle_44d665':'44d66500520fda9f2c7060c0f6b41ec48f7ab37e'}
files={
 'embedding_validator':('ttnn/cpp/ttnn/operations/embedding_backward/device/embedding_backward_device_operation.cpp',['Index tensor layout must','tile width','Output gradient tensor must']),
 'embedding_test':('tests/ttnn/unit_tests/operations/data_movement/test_backward_embedding.py',['def test_embedding_bw']),
 'pow_and_gelu_bw':('ttnn/cpp/ttnn/operations/eltwise/unary_backward/unary_backward.cpp',[' pow_bw(','where(ttnn::lez','where(ttnn::ltz','no matching backward kernel']),
 'sdpa_q_bw':('tt-train/sources/ttml/metal/ops/sdpa_bw/device/sdpa_bw_q_device_operation.cpp',['Dropout is not supported','Full (B, H, S, S) masks','Batch and sequence dimensions must match']),
 'sdpa_cpp_tests':('tt-train/tests/ops/sdpa_bw_op_test.cpp',['NIGHTLY_CausalMask_NanoGPTConfig','TEST_P(SDPABackwardGateTest']),
 'fast_lut':('tt-train/sources/ttml/ops/unary_ops.cpp',['no fast-lut backward','FAST_LUT is not supported for training']),
 'gelu_tests':('tt-train/tests/python/test_gelu.py',['def test_gelu_variant_forward_backward','def test_gelu_fast_lut']),
 'pow_tests':('tests/ttnn/nightly/unit_tests/operations/eltwise/backward/test_backward_pow.py',['def test_bw_unary_pow_at_zero','def test_bw_unary_pow_input_zero','mapping the wrong answer onto the right one']),
 'norm_kernel':('ttnn/cpp/ttnn/operations/moreh/moreh_norm_backward/device/kernels/moreh_norm_backward_kernel.cpp',['zero','mask']),
 'norm_regression':('tests/ttnn/nightly/unit_tests/operations/moreh/test_moreh_norm.py',['zero_slice','zero_norm','zero_input']),
}
def request(query):
 key,ref,label,path,need=query;s=requests.get('https://raw.githubusercontent.com/tenstorrent/tt-metal/'+ref+'/'+path,timeout=25)
 link='https://github.com/tenstorrent/tt-metal/blob/'+ref+'/'+path
 if s.status_code==404:return (key,label,None)
 s.raise_for_status();lines=s.text.splitlines()
 anchors={}
 for text in need:
  lineno=next((i for i,line in enumerate(lines,1) if text in line),None)
  if lineno:anchors[text]=link+'#L'+str(lineno)
 return key,label,dict(url=link,sha256=hashlib.sha256(s.content).hexdigest(),line_count=len(lines),anchors=anchors)
src={k:{} for k in revisions}
with ThreadPoolExecutor(10) as p:
 for k,label,val in p.map(request,[(k,v,l,*a) for k,v in revisions.items() for l,a in files.items()]):
  if val:src[k][label]=val
prs={k:'https://github.com/tenstorrent/tt-metal/pull/'+str(k) for k in (54440,65291,48204,55598)}
result=dict(date='2026-11-29',release_endpoint='https://github.com/tenstorrent/tt-metal/releases/tag/v0.82.0',ref_sha=revisions,files=src,release_patches=prs,commits={54440:'36e13683bbf120e6cec1d967cdf359b445e0d856',65291:'409f355d929cd3abd64bdf987f4b16ff1075d21c',48204:'3f4cf42437e729a321ec01796b7e266162fe0a2d',55598:'dbe9ba4a7acac33384936475f9abf0f1b84c7c82'},issues={k:'https://github.com/tenstorrent/tt-metal/issues/'+str(k) for k in (48201,55585)},source_skill='https://github.com/tenstorrent/skills/blob/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3/skills/models/tt-precision-review/SKILL.md')
(root/'upstream.json').write_text(json.dumps(result,indent=2))
