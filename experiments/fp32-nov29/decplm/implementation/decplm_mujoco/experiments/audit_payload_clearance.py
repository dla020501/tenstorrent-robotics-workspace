"""실제 USD 모서리와 기록된 자세로 payload 원점 높이·바닥 이격을 구분한다.

접촉 센서나 논문의 공식 drop 판정을 대체하지 않는다. 회전한 상자의 원점이
높아도 한 모서리는 바닥에 닿을 수 있어, 기하학적 최저점을 별도로 계산한다.
"""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,Gf
from ..paths import OUTPUTS
from ..report import atomic_json


def payload_corners(scene):
    stage=Usd.Stage.Open(str(scene));shape=UsdGeom.Cube(stage.GetPrimAtPath('/World/Payload/Shape'))
    if not shape:raise ValueError('payload collision Cube를 찾지 못했습니다.')
    size=float(shape.GetSizeAttr().Get());matrix=UsdGeom.Xformable(shape).GetLocalTransformation()
    return np.array([matrix.Transform(Gf.Vec3d(*point)) for point in itertools.product([-size/2,size/2],repeat=3)])


def lowest_corner_heights(root_heights,quaternions_wxyz,corners):
    height=np.asarray(root_heights,dtype=float);quaternions=np.asarray(quaternions_wxyz,dtype=float)
    if quaternions.shape!=(len(height),4):raise ValueError('자세 기록의 크기가 다릅니다.')
    rotations=Rotation.from_quat(quaternions[:,[1,2,3,0]])
    # 바닥의 z=0만 필요하므로 x/y root 위치는 최저 높이에 영향을 주지 않는다.
    matrices=rotations.as_matrix();offsets=np.einsum('nij,kj->nki',matrices,np.asarray(corners))
    return height+offsets[:,:,2].min(axis=1)


def summarize_episode(directory,corners):
    source=directory/'measurements.json';measurements=json.loads(source.read_text())
    rows=[r for r in measurements if r['time']>5.+1e-9]
    seed=json.loads((directory/'result.json').read_text())['seed']
    if not rows:return {'seed':seed,'samples':0,'tracking_window_missing':True},[],[]
    root=np.array([r['box_bottom_height'] for r in rows]);quats=np.array([r['box_quaternion_wxyz'] for r in rows])
    lowest=lowest_corner_heights(root,quats,corners);near=lowest<=.002
    return {'seed':seed,'samples':len(rows),'tracking_window_missing':False,
        'minimum_corner_height_m':float(lowest.min()),'mean_corner_height_m':float(lowest.mean()),
        'fraction_corner_le_2mm':float(near.mean()),
        'fraction_root_gt_8cm_and_corner_le_2mm':float(np.mean((root>.08)&near)),
        'measurements_sha256':hashlib.sha256(source.read_bytes()).hexdigest()},root.tolist(),lowest.tolist()


def main():
    root=OUTPUTS/'reproduction';pilot=json.loads((root/'native_contract_pilot.json').read_text())
    scene=root/'native_contract_v3_runtime_snapshot/evaluation-scene.usdc';corners=payload_corners(scene)
    runs=[{'label':'original','iteration':0,'batch_id':pilot['baseline_batch']['id']}]+[
        {'label':e['trained_backend'],'iteration':e['iteration'],'batch_id':e['evaluation_batch_id']}
        for e in pilot['policy_evaluations'] if e['iteration']==64]
    results=[]
    for run in runs:
        directory=root/'evaluation_batches'/run['batch_id'];batch=json.loads((directory/'batch.json').read_text())
        if batch['status']!='completed':raise ValueError('완료된 평가만 검사합니다.')
        episodes=[];roots=[];heights=[]
        for episode in sorted(directory.glob('episode-*/result.json')):
            summary,r,h=summarize_episode(episode.parent,corners);episodes.append(summary);roots+=r;heights+=h
        root_z=np.asarray(roots);corner_z=np.asarray(heights)
        results.append({**run,'checkpoint_sha256':batch['checkpoint_sha256'],'episodes':episodes,
            'requested_episodes':batch['requested_episodes'],'completed_episodes':len(episodes),
            'episodes_without_window':sum(e['samples']==0 for e in episodes),'pooled_samples':len(corner_z),
            'pooled_mean_corner_height_m':float(corner_z.mean()),
            'pooled_corner_le_2mm_percent':float(100*np.mean(corner_z<=.002)),
            'pooled_root_gt_8cm_and_corner_le_2mm_percent':float(100*np.mean((root_z>.08)&(corner_z<=.002))),
            'any_corner_le_2mm_episodes':sum(e.get('fraction_corner_le_2mm',0)>0 for e in episodes),
            'corner_height_quantiles_m':np.percentile(corner_z,[0,5,50,95,100]).tolist()})
    source=Path(__file__).read_bytes();(root/'payload_clearance_analysis.py.txt').write_bytes(source)
    report={'runs':results,'scene_sha256':hashlib.sha256(scene.read_bytes()).hexdigest(),
        'payload_local_corners_m':corners.tolist(),'ground_plane_z_m':0.,'threshold_m':.002,
        'analysis_source_sha256':hashlib.sha256(source).hexdigest(),'paper_reproduced':False,
        'scope':'5초 이후 실제 자세와 USD cube8모서리의 기하학적 최저 높이.2mm는 명시한 근접 진단 기준이며 실제 접촉력·낙하·논문 공식 drop 정의가 아니다. 바닥에 닿은 채 회전하면 root 높이가 양수일 수 있다.'}
    atomic_json(root/'payload_clearance_native_v3_32.json',report)
    print(json.dumps([{k:r[k] for k in ['label','pooled_corner_le_2mm_percent','pooled_root_gt_8cm_and_corner_le_2mm_percent']} for r in results]))


if __name__=='__main__':main()
