"""Compile the pinned Transformers 4.51.3 VQ optimizer groups on CPU/meta.

Reference wheels are extracted into a private data-volume directory; the shared
Python environment is unchanged. No model weights or NPU buffers are created.
"""
import ast
import hashlib
import inspect
import json
import sys
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()


def main():
    root=Path('/data/s2/minseok/rdt2-assets/reference/vq_optimizer_groups')
    site=root/'site';sys.path.insert(0,str(site))
    import torch
    import transformers
    from transformers import Qwen2_5_VLConfig,Qwen2_5_VLForConditionalGeneration
    from transformers.trainer_pt_utils import get_parameter_names
    from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
    assert transformers.__version__=='4.51.3' and Path(transformers.__file__).is_relative_to(site)
    assert 'transformers==4.51.3' in Path('requirements.txt').read_text()
    package=Path(transformers.__file__).parent
    source=package/'trainer.py';tree=ast.parse(source.read_text())
    trainer=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Trainer')
    method=next(n for n in trainer.body if isinstance(n,ast.FunctionDef) and n.name=='get_decay_parameter_names')
    namespace={'get_parameter_names':get_parameter_names,'ALL_LAYERNORM_LAYERS':ALL_LAYERNORM_LAYERS}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),namespace)
    original=ast.parse(Path('vla_trainer.py').read_text())
    subclass=next(n for n in original.body if isinstance(n,ast.ClassDef) and n.name=='VLATrainer')
    assert not any(isinstance(n,ast.FunctionDef) and n.name in ['create_optimizer','get_decay_parameter_names'] for n in subclass.body)
    assets=Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    cfg=Qwen2_5_VLConfig.from_pretrained(assets,local_files_only=True)
    with torch.device('meta'):model=Qwen2_5_VLForConditionalGeneration(cfg)
    parameters=dict(model.named_parameters())
    index=json.loads((assets/'model.safetensors.index.json').read_text())['weight_map']
    assert set(parameters)==set(index) and len(parameters)==729
    assert all(p.is_meta for p in parameters.values())
    decay=set(namespace['get_decay_parameter_names'](None,model));no_decay=set(parameters)-decay
    assert len(decay)==427 and len(no_decay)==302 and not decay&no_decay
    files=[source,package/'trainer_pt_utils.py',package/'pytorch_utils.py',Path(inspect.getsourcefile(type(model))),
           Path(inspect.getsourcefile(cfg.__class__)),Path('requirements.txt'),Path('train.py'),Path('vla_trainer.py')]
    record={'format':'rdt2-vq-decay-groups-v1','reference_transformers':'4.51.3','parameter_count':sum(p.numel() for p in parameters.values()),
        'parameter_tensors':len(parameters),'decay':sorted(decay),'no_decay':sorted(no_decay),
        'config_sha256':hashlib.sha256((assets/'config.json').read_bytes()).hexdigest(),
        'index_sha256':hashlib.sha256((assets/'model.safetensors.index.json').read_bytes()).hexdigest(),
        'reference_source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'reference_wheels_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'wheels').glob('*.whl'))},
        'method_ast_sha256':hashlib.sha256(ast.dump(method).encode()).hexdigest(),
        'cpu_meta_model_only':True,'npu_executions':0,'forbidden_layer_types':[str(t) for t in ALL_LAYERNORM_LAYERS]}
    Path('tenstorrent/vq_decay_groups.json').write_text(json.dumps(record,indent=2)+'\n')
    (root/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k not in ['decay','no_decay','reference_source_sha256','reference_wheels_sha256']},indent=2))


if __name__=='__main__':main()
