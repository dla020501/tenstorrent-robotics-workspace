"""Build compact public source, evidence and summary, retaining real logs for every quantitative assertion."""
import hashlib,json,re,subprocess,zipfile
from pathlib import Path
from pack_pilot import main as assemble_pilot
R=Path(__file__).resolve().parent;T=R/'traces';L=R/'logs'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
metal='f1f4ff75579ebd7a69c7da52d45368f273026d85'
base=f'https://github.com/tenstorrent/tt-metal/blob/{metal}/ttnn/cpp/ttnn/operations/'
def cliplog(path):
 lines=path.read_text(errors='replace').splitlines();return '\n'.join(l for l in lines if ('Reader indices buffer page size' in l or 'reader_indices_actual_page_size.value() <=' in l or 'ttnn::prim::get_cb_info' in l or 'op_slicing.cpp:' in l or 'DRAM Auto slice' in l or 'nonfinite state' in l or (l.startswith(('step','heldout','loss','training','STAGE','projection cpu ','projection tt ','allconv tt ','pointwise tt ')) and len(l)<450) or ('Opening local chip ids' in l) or l.startswith('RESULT ') or ('Error code: 13' in l and len(l)<150) or ('No space' in l and len(l)<200)))+'\n'
def array(f):
 x=read(f);k=f.stem;log=L/(k+'.log');m=re.search(r'Reader indices buffer page size (\d+) exceeds worst-case CB size (\d+)',log.read_text(errors='replace'))
 chip={'11_dw':20,'13_dw':20,'15_dw':20,'16_dw':23,'20_dw':23}.get(k,19)
 x['physical_chip']=chip
 detail=re.search(r'Tried up to (\d+) slices for (width|height)-slicing on output dimension (\d+). Available L1: (\d+) bytes',log.read_text(errors='replace'))
 if detail:x['ttnn_auto_slicing']={'max_slices':int(detail[1]),'axis':detail[2],'output_dimension_size':int(detail[3]),'available_l1_bytes':int(detail[4])}
 if m:x['ttnn_reader_metadata_bytes']={'actual':int(m[1]),'bound':int(m[2])}
 (T/(k+'.log')).write_text(cliplog(log));return x
def archive(out,files):
 with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for p in sorted(set(files)):z.write(p,str(p.relative_to(R)))
def main():
 orig=Path('/data/s2/minseok/fp32-nov29/tasks/act-norm/native.log');(T/'original.log').write_text(cliplog(orig));obs=read(R/'layers.json')
 tests={f.stem:array(f) for f in T.glob('[0-9][0-9]_*.json')};batch={}
 for f in T.glob('boundary*.json'):
  d=array(f);n=d['batch'];d['single_block_reference_bytes_for_fullest_shard']=(2+2*min(32,n))*2;batch[str(n)]=d
 alt={f.stem:array(f) for f in [T/'vector.json',T/'equivalent.json']}
 summary=dict(kind='ACT native Conv2d weight-gradient diagnostic',original_stage='first training backward/optimizer synchronization of full 51,613,582-parameter ACT with vector LayerNorm; native convolution backward',primary_chip=19,shape_sweep_chips=[19,20,23],hardware='Blackhole',compile_options={'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'},precision='FP32 tensors. Native matrix/convolution instructions may use TF32-equivalent inputs. The explicit SFPU rescue is a separate full-FP32 arithmetic graph.',source_versions=read(R/'versions.json'),weights_sha256=obs['checkpoint_sha'],sample_file_sha256=obs['sample_file_sha'],matched_source_cpu_loss=obs['loss'],selected_layer=obs['order'][0],native=tests,controls=alt,batch_boundary=batch,
 pins={'ACT_source':'https://github.com/huggingface/lerobot/blob/b883328e6c95681ca90a18b102e4ae5e1f91e2bf/src/lerobot/policies/act/modeling_act.py','ACT_published_checkpoint':'https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human','TT_XLA_pins_MLIR':'https://github.com/tenstorrent/tt-xla/blob/941a6b866a9284cadd4b33e3c4b0dc973b3e8ba5/third_party/CMakeLists.txt','MLIR_pins_metal':'https://github.com/tenstorrent/tt-mlir/blob/6b2d83bbee7bc60e8521b814368d32785df6cd73/third_party/CMakeLists.txt','auto_slice_limit':base+'sliding_window/op_slicing/op_slicing.cpp#L257-L270','actual_reader_page':base+'conv/conv2d/device/conv2d_op_sharded_program_factory.cpp#L663-L688','rejected_limit':base+'conv/conv2d/conv2d_op_program_factory_common.cpp#L309-L326','window_origins':base+'sliding_window/sliding_window.cpp#L349-L389','segment_encoding':base+'sliding_window/sliding_window.cpp#L1087-L1130'},original_error_fingerprint='132 > 64 bytes from ttnn::prim::get_cb_info (matching isolated weight grad). The original asynchronous full-model traceback did not print the MLIR layer name.',scope_limit='The sweep varies only transformed input batch/channel slices, while keeping the exact live weight, kernel, input feature size, policy data, target device, and compiler configuration. Conclusions do not establish a universal channel threshold, nor a general failure of Conv2d autograd.')
 (R/'conv-audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
 pilot=assemble_pilot(R,cliplog)
 code=[R/n for n in ['README.md','capture.py','probe.py','pointwise.py','boundary.py','act_conv.py','act_norm.py','target_grad.py','pilot.py','eval_pilot.py','capture_video.py','act_full_env.py','act_full_sim.sh','run.sh','pilot_run.sh','sweep.sh','extra.sh','boundary.sh','pack.py','pack_pilot.py','act_train_inputs.py']]
 archive(R/'conv-audit-code.zip',code)
 data=[pilot,R/'conv-audit.json',R/'versions.json',R/'layers.json',*T.glob('*'),R/'inputs/model.encoder_img_feat_input_proj.pt']
 archive(R/'conv-audit-evidence.zip',data)
if __name__=='__main__':main()
