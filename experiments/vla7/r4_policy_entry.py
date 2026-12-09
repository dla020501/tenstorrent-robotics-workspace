from pathlib import Path
import sys,types,runpy
base=Path(__file__).resolve().parent/'src/RL4VLA'
for name in ('prismatic','prismatic.extern','prismatic.extern.hf'):
    pkg=types.ModuleType(name);pkg.__path__=[str(base/'openvla'/name.replace('.','/'))];sys.modules[name]=pkg
sys.path.insert(0,str(base/'SimplerEnv'))
sys.argv[0]=str(base/'SimplerEnv/simpler_env/train_ms3_ppo.py')
runpy.run_path(sys.argv[0],run_name='__main__')
