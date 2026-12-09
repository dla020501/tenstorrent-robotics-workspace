import sys
from pathlib import Path
from tt_smolvla import batched_evaluate as ev
class Cpu:
    def __init__(self,device_ids):pass
    def statistics(self):return {'execution':'pytorch_cpu'}
    def close(self):pass
if __name__=='__main__':
    out=Path('/workspace/workspace/outputs')
    mode=sys.argv[1]
    sys.argv=[sys.argv[0],'--checkpoint',str(out/'posttrain_libero/checkpoints/step_001000'),'--stats',str(out/'posttrain_libero/stats.json'),'--suites','libero_spatial','--task-ids','0','--episodes-per-task','1','--batch-size','1','--device-ids','0','--seed','42','--output',str(out/'vla7'/('smol_'+mode))]
    if mode=='cpu':
        ev.TTBackend=Cpu
        ev.install_ttnn=lambda policy,backend:None
    ev.main()
