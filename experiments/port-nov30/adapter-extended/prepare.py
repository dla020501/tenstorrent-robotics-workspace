from pathlib import Path
import shutil
old=Path('/data/s2/minseok/fp32-nov29/vla-libero')
d=Path(__file__).parent
for name in ('src','downloads'):
 if not (d/name).exists(): (d/name).symlink_to(old/name,target_is_directory=True)
for name in ('record.py','sim_eval.py','libero_client.py'):
 shutil.copy2(old/name,d/name)
for name in ('clips','logs','work'):
 (d/name).mkdir(exist_ok=True)
a=(old/'sim.py').read_text().replace('suite.get_task_init_states(0)[0]',"suite.get_task_init_states(0)[int(__import__('os').environ['ROLLOUT_INIT'])]")
(d/'sim.py').write_text(a)
# Same input preprocessing and published full head as the earlier port, frozen
# throughout this last-layer feature and rollout experiment.
s=(old/'adapter_torch.py').read_text().split('samples=[]\n')[0].replace('torch.set_num_threads(6)','torch.set_num_threads(3)').replace('collecting=True','collecting=False')
(d/'policy.py').write_text(s+'\nbe.enabled=False\n')
