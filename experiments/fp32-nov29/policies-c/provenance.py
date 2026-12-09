from pathlib import Path
import hashlib,json,subprocess
from zipfile import ZipFile
import os
root=Path(__file__).resolve().parent;old=Path('/data/s2/minseok/vla7')
def hashed(p):
 with p.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
 return dict(name=p.name,bytes=p.stat().st_size,sha256=h)
reps={}
for name in ('HumanVLA','DexVLA','EdgeVLA','FlowPolicy'):
 path=old/'src'/name
 def git(*args):return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()
 reps[name]=dict(url=git('remote','get-url','origin'),commit=git('rev-parse','HEAD'))
fmap={'human':old/'downloads/HumanVLA/student.pth','dex_stage1':old/'downloads/scale_dp_l/open_scale_dp_l_backbone.ckpt','dex_train_47':old/'demos/dex/episode_47.hdf5','dex_holdout_48':old/'demos/dex/episode_48.hdf5','edge_dino':old/'downloads/merge_dino.safetensors','edge_siglip':old/'downloads/merge_siglip.safetensors','flow_initial_local128':old/'generated/flow-extended-cpu.pt','edge_train_libero':next(Path('/data/libero/libero_spatial').glob('*between*ramekin*'))}
for sub in ('Qwen2-0.5B','Qwen2-VL-2B-Instruct'):
 for p in (old/'downloads'/sub).glob('*.safetensors'):
    fmap[sub+'/'+p.name]=p
for p in sorted((old/'demos/flow/adroit_hammer_expert.zarr').rglob('*')):
 if p.is_file():fmap['flow_demos/'+str(p.relative_to(old/'demos/flow'))]=p
for path in (root/'human-motion').glob('*'):
 if path.is_file():fmap['human_motion/'+path.name]=path
fmap['human_author_video']=old/'src/HumanVLA/demo/laptop_vision_language_merge.mp4'
fmap['human_task_list']=old/'src/HumanVLA/data/HITR_tasks/HITR_test.json'
fmap['flow_expert']=old/'src/FlowPolicy/third_party/VRL3/vrl3_ckpts/vrl3_hammer.pt'
public=dict(human_student='https://drive.google.com/drive/folders/1Sg73ooIpFFBK195QmCJ181bBuKFRqeiA',human_HITR='https://drive.google.com/drive/folders/1nKpy4bRy7QTg_bzCj4mYoaWTCnW8Cgi7',hssd='https://huggingface.co/datasets/hssd/hssd-models',dex_demos='https://huggingface.co/datasets/lesjie/dexvla_example_data',dex_stage1='https://huggingface.co/lesjie/scale_dp_l',qwen_dex='https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct',qwen_edge='https://huggingface.co/Qwen/Qwen2-0.5B',edge_dino='https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m',edge_siglip='https://huggingface.co/timm/vit_so400m_patch14_siglip_224.webli',edge_author='https://kscale-public.s3.amazonaws.com/evla_18092024/evla_18092024.tar.gz',edge_libero='https://github.com/Lifelong-Robot-Learning/LIBERO',skills=subprocess.check_output(['git','-C','/tmp/tt-readiness-skills','remote','get-url','origin'],text=True).strip())

payload=dict(repos=reps,upstream_assets=public,author_skill_commit='fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3',assets={k:dict(**hashed(p),path=str(p)) for k,p in fmap.items()},weights={p.name:hashed(p) for p in (root/'weights').glob('*.pt')})
(root/'records/provenance.json').write_text(json.dumps(payload,indent=2))
