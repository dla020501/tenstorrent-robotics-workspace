import hashlib,json,subprocess,concurrent.futures
from pathlib import Path
import requests
root=Path(__file__).parent.resolve()
out=Path('/workspace/workspace/outputs/vla7')
repos={}
for repository in sorted((root/'src').iterdir()):
    if not (repository/'.git').exists():continue
    def git(*args):return subprocess.check_output(['git','-C',repository,*args],text=True).strip()
    repos[repository.name]=dict(url=git('remote','get-url','origin'),commit=git('rev-parse','HEAD'))
for name,path in [('ggml_llama_cpp',str(root/'build/_deps/llama-src')),('project_lerobot','/workspace/workspace/third_party/lerobot'),('sim_LIBERO','/workspace/workspace/third_party/LIBERO'),('tenstorrent_skills','/tmp/tt-readiness-skills')]:
    p=Path(path)
    if (p/'.git').exists():
        repos[name]=dict(url=subprocess.check_output(['git','-C',p,'remote','get-url','origin'],text=True).strip(),commit=subprocess.check_output(['git','-C',p,'rev-parse','HEAD'],text=True).strip())
hf=['WenyaoZhang/DreamVLA','lerobot/smolvla_base','HuggingFaceTB/SmolVLM2-500M-Video-Instruct','VLA-Adapter/LIBERO-Object-Pro','moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10','vrfai/pi0-libero-finetuned-v044-gguf','vrfai/openvla-oft-libero-gguf','vrfai/vla-adapter-libero-gguf','vrfai/gr00tn1d5-libero-object-gguf','vrfai/octo-small-libero-gguf','FYX026/MergeVLA-LIBERO','openvla/openvla-7b-finetuned-libero-spatial','lerobot/pi0_libero_finetuned_v044','lerobot/act_aloha_sim_transfer_cube_human','lerobot/diffusion_pusht','Qwen/Qwen2-VL-2B-Instruct','Qwen/Qwen2-0.5B','lesjie/scale_dp_l','Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b','timm/vit_large_patch14_reg4_dinov2.lvd142m','timm/vit_so400m_patch14_siglip_224.webli']
def meta(rid):
    resp=requests.get('https://huggingface.co/api/models/'+rid,timeout=30)
    return rid,dict(api_http=resp.status_code,current_resolved_revision=resp.json().get('sha'),url='https://huggingface.co/'+rid)
with concurrent.futures.ThreadPoolExecutor(8) as e:resources=dict(e.map(meta,hf))
files={}
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for p in sorted((root/'downloads').rglob('*')):
    if not p.is_file() or p.suffix not in ['.gguf','.pt','.safetensors','.pth','.ckpt','.bin']:continue
    if any(s in p.as_posix() for s in ['/edgevla-tiny-fmb/','/flow-trained-','/rl-features','/optimizer']):continue
    files[str(p.relative_to(root))]=dict(bytes=p.stat().st_size,sha256=digest(p))
demos={}
for p in sorted((root/'demos').rglob('*')):
    if p.is_file() and p.suffix in ('.hdf5','.parquet','.mp4','.zip'):demos[str(p.relative_to(root))]=dict(bytes=p.stat().st_size,sha256=digest(p))
for d,pattern in [('libero_object','*alphabet*'),('libero_spatial','*between*ramekin*')]:
    p=next(Path('/data/libero',d).glob(pattern));demos[str(p)]=dict(bytes=p.stat().st_size,sha256=digest(p))
asset_urls={'two_physical_robot_episode_files':'https://huggingface.co/datasets/lesjie/dexvla_example_data','dream_task_checkpoint':'https://huggingface.co/WenyaoZhang/DreamVLA','evaluation_LIBERO':'https://github.com/Lifelong-Robot-Learning/LIBERO','ACT_demonstrations':'https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human','PushT_demonstrations':'https://huggingface.co/datasets/lerobot/pusht','FlowPolicy_data_and_HumanVLA_assets':'See the pinned author repositories and downloads in the evidence pack.'}
local_smol_path=Path('/workspace/workspace/outputs/posttrain_libero/checkpoints/step_001000/pretrained_model/model.safetensors')
files[str(local_smol_path)]=dict(bytes=local_smol_path.stat().st_size,sha256=digest(local_smol_path))
for name in ['pi0_cpu.pt','pi0_tt.pt','dream_cpu.pt','dream_tt.pt','edge_cpu.pt','edge_tt.pt','rl-RL4VLA.pt','rl-VLA-RFT.pt','rl-RLinf-VLA.pt','act_device_trained.pt','act_corpus_features.pt','flow-extended-cpu.pt','flow-extended-tt.pt']:
 p=root/'generated'/name
 if p.is_file():files[str(p.relative_to(root))]=dict(bytes=p.stat().st_size,sha256=digest(p))
zarr=root/'demos/flow/adroit_hammer_expert.zarr'
items=sorted(p for p in zarr.rglob('*') if p.is_file())
h=hashlib.sha256()
for p in items:h.update(str(p.relative_to(zarr)).encode()+b'\0'+bytes.fromhex(digest(p)))
demos[str(zarr.relative_to(root))]=dict(files=len(items),bytes=sum(p.stat().st_size for p in items),tree_sha256=h.hexdigest(),algorithm='sorted POSIX relative paths, each UTF-8 followed by NUL and raw SHA256 of the file')
patches={n:digest(root/n) for n in ('pi0_blackhole.patch','openvla_blackhole.patch','ggml-port.patch')}
git_patch=root/'pi0_blackhole.patch'
json.dump(dict(public_assets=asset_urls,port_patch_sha256=patches,tt_metal_patch_sha256=digest(git_patch),date='2026-11-24',hardware='Blackhole Galaxy. Primary hardware comparisons used one masked physical chip on a shared AMD EPYC 9354P host. An additional OpenVLA device-initialization experiment attempted two chips. Simulation runs on CPU.',git=repos,huggingface=resources,weight_files=files,demonstrations=demos),open(out/'provenance.json','w'),indent=2)
