"""Prepare the native simulator tree from the public pinned MAPush checkout. Does not overwrite upstream files."""
from pathlib import Path
import shutil
from mapush_policy import UPSTREAM

def replace_once(path,old,new,count=1):
    src=path.read_text()
    if src.count(old)!=count:raise ValueError(f'Unexpected upstream revision: {path}')
    path.write_text(src.replace(old,new))

if __name__=='__main__':
    dest=Path(__file__).resolve().parent/'native/upstream'
    if dest.is_symlink():
        print('Using the existing patched MAPush simulator tree at',dest.resolve())
        raise SystemExit(0)
    dest.mkdir(parents=True,exist_ok=True)
    for name in ('mqe','task','openrl_ws'):
        shutil.copytree(UPSTREAM/name,dest/name,dirs_exist_ok=True)
    for name in ('resources','results'):
        out=dest/name
        if not out.exists():out.symlink_to(UPSTREAM/name,target_is_directory=True)
    shutil.copyfile(dest/'task/cuboid/config.py',dest/'mqe/envs/configs/go1_push_mid_config.py')
    replace_once(dest/'mqe/envs/base/base_task.py','self.graphics_device_id = self.sim_device_id',
                 'self.graphics_device_id = -1 if self.headless else self.sim_device_id')
    replace_once(dest/'mqe/envs/wrappers/go1_push_mid_wrapper.py','device="cuda"','device=self.device',count=2)
    replace_once(dest/'openrl_ws/utils.py','torch.from_numpy(0.5 * actions).cuda()',
                 'torch.from_numpy(0.5 * actions).to(self.env.device)')
    replace_once(dest/'openrl_ws/test.py','PPONet(env, device="cuda")','PPONet(env, device=args.rl_device)')
