"""Evaluate ground clearance from all eight USD collision-box corners, retaining failed trials."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clearance(records):
    # USD payload frame at center of bottom face. Widths are half extents
    # of /World/Payload/Shape. Height of parent frame alone can increase on tipping.
    local_corners = np.array(list(itertools.product([-.2667,.2667],[-.1905,.1905],[0.,.7])),dtype=np.float32)
    q = np.array([r['box_quaternion_wxyz'] for r in records],dtype=np.float32)
    q /= np.linalg.norm(q,axis=1,keepdims=True)
    w,x,y,z = q.T
    world_up_in_body = np.column_stack((2*(x*z-w*y), 2*(y*z+w*x), 1.-2*(x*x+y*y)))
    origin_z = np.array([r['box_bottom_height'] for r in records],dtype=np.float32)
    return origin_z + (world_up_in_body @ local_corners.T).min(axis=1)


def tracking_fp32(rows):
    def column(key):
        return np.asarray([r[key] for r in rows],dtype=np.float32)
    q=column('box_quaternion_wxyz')
    q/=np.sqrt(np.sum(q*q,axis=1,keepdims=True,dtype=np.float32))
    w,x,y,z=q.T
    r=np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=1).reshape(-1,3,3)
    cmd=column('command')
    linear=np.einsum('nji,nj->ni',r,column('box_linear_velocity_world'),dtype=np.float32)[:,:2]-cmd[:,:2]
    angular=np.einsum('nji,nj->ni',r,column('box_angular_velocity_world'),dtype=np.float32)[:,2]-cmd[:,2]
    height=column('box_bottom_height')-cmd[:,3]
    assert linear.dtype==angular.dtype==height.dtype==np.float32
    return dict(linear_vector_rmse_m_s=float(np.sqrt(np.mean(np.sum(linear*linear,axis=1,dtype=np.float32),dtype=np.float32))),
                angular_rmse_rad_s=float(np.sqrt(np.mean(angular*angular,dtype=np.float32))),
                height_mae_m=float(np.mean(np.abs(height),dtype=np.float32)))

def score(directory):
    result = json.loads((directory/'result.json').read_text())
    records = json.loads((directory/'measurements.json').read_text())
    considered = [r for r in records if r['time'] > 5]
    floor = clearance(considered) if considered else np.array([])
    lifted = floor >= .02
    segments = [(int(a[0]), int(a[-1])) for a in np.split(np.flatnonzero(lifted),
                np.flatnonzero(np.diff(np.flatnonzero(lifted)) > 1)+1) if len(a)]
    grasps = [(a,b) for a,b in segments if b-a+1 >= 25]
    xy = np.array([r['box_xy'] for r in considered],dtype=np.float32)
    completed = result['steps']==700
    span = 0. if not grasps else float(np.linalg.norm(xy[grasps[0][1]]-xy[grasps[0][0]]))
    retained = bool(grasps and grasps[0][1] == len(considered)-1)
    success = completed and not result['robot_failure'] and retained and span >= .10
    tracking=tracking_fp32(considered) if considered else {}
    video=directory/'evaluation.mp4'
    return dict(seed=result['seed'], training=result['policy'], inference=result['backend'],
        policy_sha256=result['policy_checkpoint_sha256'],initial_actor_sha256=result['initial_actor_observation_sha256'],
        steps=result['steps'],seconds=result['simulation_seconds'], official_success=None, local_success=bool(success),
        success_reason='retained_lift_and_move' if success else ('robot_failure' if result['robot_failure'] else ('no_sustained_lift' if not grasps else ('regrounded_after_lift' if not retained else 'insufficient_displacement'))),
        robot_failure=result['robot_failure'],local_peak_min_corner_m=float(floor.max()) if len(floor) else None,
        final_min_corner_m=float(floor[-1]) if len(floor) else None,
        longest_lift_s=max(((b-a+1)*.02 for a,b in segments), default=0.),
        first_sustained_lift_displacement_m=span,linear_vector_rmse_m_s=tracking.get('linear_vector_rmse_m_s'),
        angular_rmse_rad_s=tracking.get('angular_rmse_rad_s'),frame_height_mae_m=tracking.get('height_mae_m'),
        fallback_counters=result['backend_statistics']['xla_cpu_fallback_counters'],
        metrics_path=str(directory/'result.json'),measurement_path=str(directory/'measurements.json'),
        recorded_state_path=str(directory/'state.npz'),video_path=str(video) if video.is_file() else None,
        video_sha256=sha(video) if video.is_file() else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    episodes=[score(p.parent) for p in sorted((args.directory/'rollouts').glob('*/*/result.json'))]
    arms={}
    for e in episodes:
        arms.setdefault(e['training']+'--'+e['inference'],[]).append(e)
    aggregate={}
    for name,group in arms.items():
        aggregate[name]=dict(episodes=len(group), successes=sum(r['local_success'] for r in group),
            failures=sum(r['robot_failure'] for r in group),
            sustained_lift_trials=sum(r['longest_lift_s']>=.5 for r in group),
            mean_peak_min_corner_m=np.mean([r['local_peak_min_corner_m'] for r in group],dtype=np.float32),
            mean_longest_lift_s=np.mean([r['longest_lift_s'] for r in group],dtype=np.float32),
            mean_linear_vector_rmse_m_s=np.mean([r['linear_vector_rmse_m_s'] for r in group],dtype=np.float32),
            mean_height_mae_m=np.mean([r['frame_height_mae_m'] for r in group],dtype=np.float32),
            mean_angular_rmse_rad_s=np.mean([r['angular_rmse_rad_s'] for r in group],dtype=np.float32))
    data=dict(protocol='Local criterion in 5<t≤14 s. First contiguous stretch of >=25 control frames (0.5 s) with lowest USD box corner >=2 cm must continue until 14 s, span planar net displacement >=10 cm, and neither robot may fall/trigger collision termination. Tracking errors are separate, height tracking uses authored frame origin. Official success threshold unavailable.', 
              derived_from_scene=dict(local_box_center=[0,0,.35],collision_half_extents=[.2667,.1905,.35],mass_kg=2),
              aggregate=aggregate,episodes=episodes)
    (args.directory/'episode-manifest.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,default=float))


if __name__=='__main__':
    main()
