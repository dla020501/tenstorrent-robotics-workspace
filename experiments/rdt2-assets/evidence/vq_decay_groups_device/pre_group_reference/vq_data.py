"""Original VQ collator, extracted without importing CUDA/distributed training.

This is the same trusted-source AST adapter used by prepare_vq_training_inputs.
Only raw images, labels, token IDs and processor metadata run on the host.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import torch


def original_vq_collator(processor,instructions):
    tree=ast.parse(Path('train.py').read_text())
    train=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='train')
    collate=next(node for node in train.body if isinstance(node,ast.FunctionDef) and node.name=='collate_fn')
    namespace={'torch':torch,'processor':processor,'instructions':instructions,'args':SimpleNamespace(image_corruption=False)}
    exec(compile(ast.Module(body=[collate],type_ignores=[]),'train.py','exec'),namespace)
    return namespace['collate_fn']
