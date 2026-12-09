"""Run the authors' world worker import, hardware enumeration and actor factory on this host."""
import json,os,sys,types,traceback
from pathlib import Path
import torch
repo=Path('/data/s2/minseok/vla7/src');here=Path(__file__).parent
name=sys.argv[1];torch.set_default_dtype(torch.float32)
result={'study':name,'default_dtype':str(torch.get_default_dtype()),'chip_visible':os.environ['TT_VISIBLE_DEVICES'],'device_files':len(list(Path('/dev/tenstorrent').glob('[0-9]*')))}
try:
    if name=='VLA-RFT':
        sys.path.insert(0,str(repo/'VLA-RFT/train/verl'))
        from verl.workers.world_model import DataParallelWorldModel
        result['import_world_worker']=True
    if name=='RLinf-VLA':
        sys.path.insert(0,str(repo/'RLinf'))
        from rlinf.scheduler.hardware.accelerators.accelerator import Accelerator,AcceleratorManager
        result['registered']=[str(k) for k in AcceleratorManager.manager_register]
        result['recognized']=str(Accelerator.enumerate(0))
    if name=='RL4VLA':
        r=repo/name
        for k in ('prismatic','prismatic.extern','prismatic.extern.hf'):
            m=types.ModuleType(k);m.__path__=[str(r/'openvla'/k.replace('.','/'))];sys.modules[k]=m
        sys.path.insert(0,str(r/'SimplerEnv'))
        from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy
        args=types.SimpleNamespace(vla_path=str(repo.parent/'downloads/openvla-7b-finetuned-libero-spatial'),use_lora=False)
        p=OpenVLAPolicy(args,device_id=0)
        result['constructed']=True
except Exception as e:
    result['exception_type']=type(e).__name__;result['stage_error']=str(e);result['traceback']=traceback.format_exc()
(here/'strict'/('author-'+name+'.json')).write_text(json.dumps(result,indent=2))
print(name,result.get('stage_error',result.get('recognized','completed')))
