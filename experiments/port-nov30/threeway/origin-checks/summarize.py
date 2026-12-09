"""Collect source provenance, CPU counters and the limitations of the four three-way rows."""
import datetime
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

out=Path(__file__).resolve().parent
prior=Path('/data/s2/minseok/fp32-nov29/policies-c/records')
def read(name,root=out):
    return json.loads((root/name).read_text())
dex=read('dex.json')
endpoints=read('availability.json')
d='https://github.com/juruobenruo/DexVLA/blob/fc21a822f4c774e242eb6f1ab4a235788de7aba9/'
e='https://github.com/kscalelabs/evla/blob/e814a13e76d2b5625c8809596478c40364382346/'
h='https://github.com/AllenXuuu/HumanVLA/blob/b910bb1543a0ae18bd4167990b568dd389f05e52/'
b=read('blockers.json',prior)
data={
    'date_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'scope':'New CPU probes and anonymous release checks. NPU results referenced here are earlier component-level experiments. No paper-level three-way success comparison was executed for these four.',
    'diVLA_and_dex_fixture':dex['fixture'],
    'models':{
        'divla':{
            'model':'Diffusion-VLA / DiVLA (Wen et al., ICML 2025)',
            'official':{'paper':'https://proceedings.mlr.press/v267/wen25g.html','project':'https://diffusion-vla.github.io/','explicit_shared_repository':d+'README.md#diffusion-vla','recipe':d+'scripts/train_divla.sh','wrapper':d+'qwen2_vla/models/modeling_qwen2_vla.py#L1722','unet':d+'policy_heads/models/unet_diffusion/modeling_unet_diffusion.py#L155','base':'https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct','data':'https://huggingface.co/datasets/lesjie/dexvla_example_data','default_environment':d+'evaluate/smart_eval_agilex.py#L203'},
            'recipe':'The paper authors publish DiVLA training in the DexVLA repository. UNet head with no pretrained action expert, FiLM, LoRA, BF16/TF32, FlashAttention, 8 GPUs, batch 12 per GPU and 60,000 steps. The original setup can start from public Qwen2-VL base weights. A trained task checkpoint is needed to reproduce evaluation without first training it.',
            'full_native_author_cpu':read('author-entry.json'),
            'full_native_limits':'Complete original Qwen2VLForConditionalGenerationForVLA with base initialization and eager attention on CPU. First line moving data to CUDA halts before action loss or update. No trained task checkpoint was used. Input preprocessing and fixed eager setting are host adaptations; model source was untouched.',
            'isolated_unmodified_author_head_cpu':dex['divla'],
            'current_port':'Original UNet combine projection measured; generic Qwen2-VL vision/language features, official FiLM with untrained weights, teacher-forced gold reason, seeded UNet, dtype conversion for strict-FP32 actual head; two selected-layer updates. No original task-finetuned checkpoint identified in the author project, README or author Hugging Face listing.',
            'eval':'Success on a real paper robot remains unevaluated. Stock mock AgileX evaluator uses random observations, fixed state and no task-success signal. Single-seed ALOHA TransferCube substitute evaluated CPU and mixed port after CPU/port training; all four failed at 300 steps, a different task/robot.',
        },
        'dexvla':{
            'model':'DexVLA (Wen et al., CoRL 2025)',
            'official':{'paper':'https://arxiv.org/abs/2502.05855','project':'https://dex-vla.github.io/','release':d+'README.md#download-our-pretrained-scaledp-h-weightsstage-1','stage2_recipe':d+'scripts/train_dexvla_stage2.sh','stage3_recipe':d+'scripts/train_dexvla_stage3.sh','stage1_h':'https://huggingface.co/lesjie/scale_dp_h','stage1_l':'https://huggingface.co/lesjie/scale_dp_l','action_head':d+'policy_heads/models/transformer_diffusion/modeling_scaledp.py#L117','wrapper':d+'qwen2_vla/models/modeling_qwen2_vla.py#L1722','default_environment':d+'evaluate/smart_eval_agilex.py#L203'},
            'recipe':'Stage 1 is cross-embodiment ScaleDP pretraining. Stage 2 aligns vision-language policy to embodiment, Stage 3 post-trains a Stage 2 checkpoint. The provided Stage 3 script selects ScaleDP_H, 50 actions, all vision and language backbones trainable, 8 GPUs, 80,000 steps. The audited ScaleDP_L variant and two single-layer updates represent a separate experiment.',
            'full_native_author_cpu':read('author-entry-dexvla.json'),
            'full_native_limits':'Complete original VLA with public Qwen and Stage1-L initialization, eager attention on CPU. Stage 2/3 task weights were not supplied; original entry unconditionally transfers input IDs to CUDA.',
            'isolated_unmodified_author_head_cpu':dex['dexvla'],
            'current_port':'247 Stage 1 L tensors loaded; 12 other target keys absent, including both output projection tensors. Trained the selected output projection, with seed-initialized task/fusion components. Inference used a different FP32 timestep implementation.',
            'alternate_checkpoints':read('other-dex-checkpoints.json'),
            'alternate_checkpoint_limits':'WorldEval and RoboTwin repos have distinct action/fusion checkpoints. For three alternatives the full indexed key count and the actual final-layer weight and bias tensors were verified. The WorldEval card explicitly identifies its evaluation domain. None was identified by the original release instructions as the final policy for the real-paper tasks; no full-policy inference or success test was run on these alternative weights.',
            'eval':'Paper real-robot success not established. Same mock AgileX harness and cross-domain ALOHA limits as DiVLA.',
        },
        'edgevla':{
            'model':'K-Scale Labs EdgeVLA (2024)',
            'official':{'source':e+'README.md','evla_recipe':e+'prismatic/conf/vla.py#L239','multitoken_qwen':e+'prismatic/models/backbones/llm/multi_qwen.py#L175','projection':e+'prismatic/util/nn_utils.py#L21','stock_predict_action':e+'prismatic/models/vlas/openvla.py#L58','author_checkpoint':endpoints['endpoints']['kscale_weights']['url'],'namesake':'https://huggingface.co/enfuse/edgevla-tiny-fmb'},
            'release_check':endpoints['endpoints']['kscale_weights'],
            'author_cpu':read('edge.json'),
            'recipe':'The evla training configuration uses DINO/SigLIP and Qwen with OXE data, trainable LLM, frozen vision, FSDP full-shard, world size 80 and global batch 1280. That recipe was not run. README lists HF export as a TODO. The local 164M Enfuse Tiny FastViT model trained on FMB belongs to a different project.',
            'current_port':'Source Qwen/MLPProjector reconstruction initialized from generic component checkpoints, newly seeded last projection, two LIBERO demonstration updates. Native author predict_action CPU method demonstrably rejects the actual Qwen2TokenizerFast before any weight or image is touched. Other possible inference entry points are not ruled out by this one check.',
            'eval':'Reconstructed LIBERO action decoder and projector cannot establish the trained K-Scale author checkpoint success rate. Shared CPU failure at the tokenizer guard and the missing release are not Tenstorrent-specific.',
        },
        'humanvla':{
            'model':'HumanVLA (Xu et al., NeurIPS 2024)',
            'official':{'source':h+'README.md','train':h+'README.md#train','eval':h+'README.md#evaluation','model':h+'models/dagger/vla_network.py','task':h+'data/HITR_tasks/HITR_test.json','video':h+'demo/laptop_vision_language_merge.mp4','checkpoint':'https://drive.google.com/drive/folders/1Sg73ooIpFFBK195QmCJ181bBuKFRqeiA','required_hssd':'https://huggingface.co/datasets/hssd/hssd-models'},
            'unmodified_author_cpu_student':read('human.json'),
            'existing_mixed_only_head_on_tenstorrent':read('human-public-frames.json',prior)['results']['original'],
            'release_check':endpoints['endpoints']['hssd_required_object'],
            'previous_isaacgym_cpu_camera':b['human_raw_camera'],
            'recipe':'Teacher training uses physical humanoid state and rearrangement curriculum, followed by student distillation using Isaac Gym first-person rendering. Student weights are actually available and load strictly. HumanVLA uses Isaac Gym, not Isaac Sim.',
            'current_port':'Final actor linear probed on real motion features. Author demo RGB on real released student and task text succeeded offline. Full physics, visual/rendering, targets, and success evaluator were not reproduced by this run.',
            'eval':'Online HITR rollout has not been established on CPU or NPU in this environment: required HSSD furniture is gated, native graphics=-1 yielded camera handle -1, graphics=0 failed CUDA context. Offline image inference did run. The public video is the authors demo, not an NPU-generated HITR rollout.',
        },
    },
    'release_inventory':endpoints,'evaluator_control':b['dex_divla_stock_default'],
    'sources_in_archive':['author_cpu.py','author_entry.py','endpoints.py','other_dex_checkpoints.py','run.sh','summarize.py'],
}
(out/'origin-checks.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
with ZipFile(out/'origin-checks.zip','w',ZIP_DEFLATED) as z:
    for p in sorted(out.iterdir()):
        if p.suffix in ('.py','.sh','.json') and p.is_file():
            z.write(p,p.name)
