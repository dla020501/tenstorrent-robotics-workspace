"""GPU 없이 원본 USD의 두 관절 로봇을 PhysX에서 실제로 스텝한다."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import ovphysx,ovstage
from ovphysx import PhysX
from ovphysx.types import SimObjectType,ObjectScope
from ..paths import OUTPUTS


def read_rows(physx,stage,object_type,attribute):
    rows={}
    with ovstage.PathDictionary(stage) as paths:
        with physx.read(object_type,[attribute],scope=ObjectScope.ALL) as result:
            for group in result.groups:
                if group.is_delete:continue
                names=paths.get_path_strings(group.prim_list)
                if group.is_array:
                    for name,tensor in zip(names,group.tensors):rows[name]=tensor.numpy().copy().tolist()
                elif group.tensors:
                    for name,value in zip(names,group.tensors[0].numpy()):rows[name]=np.asarray(value).tolist()
    return rows


def main():
    directory=OUTPUTS/'reproduction/physx_reference';directory.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,default=directory/'scene-task-nominal.usda')
    parser.add_argument('--output',type=Path,default=directory/'probe-task-nominal.json')
    args=parser.parse_args()
    PhysX.set_cpu_mode(True);physx=PhysX();stage=None
    report={'engine':'ovphysx','version':ovphysx.__version__,'device':'cpu','original_isaaclab_runtime':False,'paper_reproduced':False,
            'scene':str(args.scene.resolve()),'scene_sha256':hashlib.sha256(args.scene.read_bytes()).hexdigest()}
    try:
        ovstage.population.register_usd_schemas([str(ovphysx.codeless_schema_root())])
        stage=ovstage.Stage('decplm-reference-robots')
        ovstage.population.open_usd(stage,str(args.scene),ordinal=1,domains=ovstage.PopulationDomain.ALL)
        stage.advance_write_floor(ordinal=1).wait();physx.attach_ovstage(stage,read_ordinal=1)
        physx.warmup();physx.wait_all()
        initial=read_rows(physx,stage,SimObjectType.ARTICULATION,'rootPosition')
        joints=read_rows(physx,stage,SimObjectType.ARTICULATION_JOINT,'jointPosition')
        for _ in range(100):physx.step_sync(.005)
        final=read_rows(physx,stage,SimObjectType.ARTICULATION,'rootPosition')
        report.update(steps=100,simulated_seconds=.5,initial_root_positions=initial,final_root_positions=final,joint_count=len(joints),initial_joint_degrees=joints,
                      finite=all(np.isfinite(value).all() for value in final.values()),passed=len(initial)==2 and len(joints)==36 and all(np.isfinite(value).all() for value in final.values()))
    except Exception as error:
        report.update(passed=False,error=str(error));raise
    finally:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2))
        if stage is not None:physx.detach_ovstage();stage.destroy()
        physx.destroy()
    print(json.dumps({k:v for k,v in report.items() if k!='initial_joint_degrees'},ensure_ascii=False))
if __name__=='__main__':main()
