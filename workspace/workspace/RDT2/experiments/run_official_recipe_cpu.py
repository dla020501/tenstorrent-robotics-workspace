"""Run the pinned official recipe on CPU with actual DeepSpeed ZeRO1/Gloo."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import os
os.environ.update(DS_ACCELERATOR='cpu',CUDA_VISIBLE_DEVICES='',LOCAL_RANK='0',RANK='0',WORLD_SIZE='1',
    MASTER_ADDR='127.0.0.1',MASTER_PORT='29639',MAX_JOBS='4',OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',
    TORCH_EXTENSIONS_DIR='/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116/cpu_extensions',
    HF_HUB_OFFLINE='1',WANDB_MODE='offline')

import json
import sys
import time
from pathlib import Path
import torch


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    while not (root/'download_complete.json').exists():time.sleep(5)
    complete=json.loads((root/'download_complete.json').read_text());assert complete['completed'] and complete['downloaded_shards']==71
    source=root/'upstream_cpu';os.chdir(source);sys.path.insert(0,str(source))
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    from rdt.main import parse_args
    from rdt.train import train
    from accelerate.logging import get_logger
    args=parse_args(['--deepspeed',str(source/'scripts/zero1.json'),'--config_path',str(source/'configs/rdt/post_train.yaml'),
        '--pretrained_vision_language_model_name_or_path','/data/s2/minseok/rdt2-assets/rdt2_vq',
        '--output_dir',str(root/'cpu_output'),'--webdataset_config',str(root/'dataset_config.yaml'),
        '--train_batch_size','64','--sample_batch_size','32','--max_train_steps','1000000',
        '--checkpointing_period','5000','--sample_period','1000','--checkpoints_total_limit','40',
        '--lr_scheduler','constant','--learning_rate','1e-4','--mixed_precision','bf16',
        '--dataloader_num_workers','8','--image_aug','--seed','20261116'])
    args.report_to=None
    train(args,get_logger(__name__))


if __name__=='__main__':main()
