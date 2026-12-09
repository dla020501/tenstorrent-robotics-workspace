import csv,hashlib,json,zipfile
from pathlib import Path
root=Path(__file__).parent
def read(name):return json.loads((root/(name+'.json')).read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
evidence={k:read(k) for k in ('bundle','wheel','latest','gelu','embedding-padding','attention-port','attention-latest-32','attention-latest-64')}
up=read('upstream');rows=[]
for stack in ('bundle','wheel','latest'):
 runs=evidence[stack]['runs'];assert len(runs)==9
 assert runs['embedding_bf16_len32']['mismatched']==0 and runs['embedding_bf16_len32']['components']==2048
 assert runs['embedding_fp32_len32']['status']==runs['embedding_bf16_len16']['status']=='exception'
 for n in ('pow_bw_exp1_zeros','pow_bw_exp2_zeros'):assert runs[n]['device_nonfinite']==(0 if stack=='latest' else 512)
 for name,data in runs.items():
  a=data.get('all',data);rows.append(dict(stack=stack,kernel_case=name,status=data['status'],components=a.get('components'),nonfinite=a.get('device_nonfinite'),mismatched=a.get('mismatched'),mae=a.get('mae_finite'),max_abs=a.get('max_abs_finite')))
for n,d in evidence['gelu'].items():rows.append(dict(stack='latest',kernel_case=n,status=d['status'],components=d.get('numel'),nonfinite=d.get('nonfinite'),mae=d.get('mae'),max_abs=d.get('max_abs')))
for n in ('attention-port','attention-latest-32','attention-latest-64'):
 for drop,out in evidence[n].items():
  for item,d in out.items():
   assert d['nonfinite']==0
   rows.append(dict(stack='bundle' if n=='attention-port' else 'latest',kernel_case=n+' / p='+drop+' / '+item,status='executed',components=d['n'],nonfinite=d['nonfinite'],mae=d['mae'],max_abs=d['max'],pcc=d['pcc']))
s=evidence['embedding-padding'];assert s['max_abs']==0
assert evidence['gelu']['FastLut_backward']['status']=='exception' and evidence['gelu']['Accurate_backward']['status']=='measured'
assert all(not evidence[k]['ttml_importable'] for k in ('bundle','wheel','latest'))
rows.append(dict(stack='latest',kernel_case='embedding padded length16 to32',status='executed',components=s['components'],mismatched=s['mismatched'],mae=s['mae'],max_abs=s['max_abs']))
with (root/'raw-per-case.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['stack','kernel_case','status','components','nonfinite','mismatched','mae','max_abs','pcc']);w.writeheader();w.writerows(rows)
main=up['files']['main'];release=up['files']['release_082']
summary=dict(date='2026-11-29',hardware='Blackhole Galaxy, logical chip 29 maps to physical PCIe device 21',stack={k:evidence[k]['ttnn_package'] for k in ('bundle','wheel','latest')},training_dtype='BF16 kernel inputs / FP32 CPU autograd references and difference arithmetic; targeted FP32 embedding rejection',precision_note='Each pow case had 512 zeros and 512 ones. MAE over finite elements excludes nonfinite outputs. Report counts alongside errors.',scope='Training-kernel microprobes; no policy-level training or episode.',checked=dict(cases=len(rows),rows='raw-per-case.csv',raw_files=[k+'.json' for k in evidence]),findings=dict(embedding=dict(bf16_components=2048,bf16_mismatched=0,fp32_exception=True,len16_exception=True,zero_padding_workaround=s,source=release['embedding_validator']['url']),gelu=dict(results=evidence['gelu'],source=release['fast_lut']['url'],test=main['gelu_tests']['url']),sdpa=dict(ttml_installed=False,ttnn_python_fused_bw_exported=False,upstream_separate_ttml_fused_bw=True,upstream_limitations=['nonzero dropout rejected','equal query/key sequence lengths required','mask restricted to broadcast (1,1,S,S)'],source=release['sdpa_q_bw']['url'],main=main['sdpa_q_bw']['url'],test=main['sdpa_cpp_tests']['url'],latest_primitives_square=evidence['attention-latest-32'],latest_primitives_cross=evidence['attention-latest-64']),pow=dict(old_nonfinite_per_exponent=512,latest_nonfinite_per_exponent=0,latest_cpu_mismatched=0,fix=up['release_patches']['54440'],test=up['release_patches']['65291']),clamp=dict(cpu_mismatched_per_case=0,fix=up['release_patches']['48204']),moreh_norm=dict(zero_rows_nonfinite=0,zero_rows_mismatched=0,nonzero_row_max=0.0013020634651184082,issue=up['issues']['55585'],fix=up['release_patches']['55598'])),pinned=up['ref_sha'],sources='upstream.json',archive='training-kernel-survey.zip')
(root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
files=list(root.glob('*.py'))+list(root.glob('*.sh'))+[root/'README.md',root/'summary.json',root/'raw-per-case.csv',root/'upstream.json',root/'wheel-download.json']+[root/(k+'.json') for k in evidence]+[root/n for n in ['bundle.log','wheel.log','latest.log','attention-port.log','attention-latest-32.log','attention-latest-64.log','embedding-padding.log','gelu.log']]
z=root/'training-kernel-survey.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
 for p in sorted(set(files)):f.write(p,p.name)
with zipfile.ZipFile(z) as f:assert f.testzip() is None
(root/'downloads.json').write_text(json.dumps(dict(path=z.name,bytes=z.stat().st_size,sha256=digest(z)),indent=2))
print('rows',len(rows),'zip',z.stat().st_size,digest(z))
