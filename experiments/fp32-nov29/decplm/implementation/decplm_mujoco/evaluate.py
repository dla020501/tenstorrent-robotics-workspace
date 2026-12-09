import time
import numpy as np
import torch
from PIL import Image
from .constellation_env import environment_for_profile
from .policy import load_policy,load_locomotion
from .report import atomic_json
from .math_utils import quat_matrix
from .evaluation_metrics import commanded_transport


def evaluate(args,backend,reporter):
    torch.set_num_threads(1)
    policy=backend.prepare(load_policy(args.checkpoint)).eval()
    lower=backend.prepare(load_locomotion())
    command=[args.vx,args.vy,args.wz,args.height]
    env_class,spec=environment_for_profile(getattr(args,'reward_profile','finetune'))
    atomic_json(reporter.directory/'reward_spec.json',spec)
    if getattr(args,'physics_engine','mujoco')=='physx':
        from .physx_vector_env import PhysXVectorEnv
        env=PhysXVectorEnv(args.num_envs,args.seed,training=False,low_noise=not args.no_low_noise,command=command,
            episode_seconds=getattr(args,'episode_seconds',15.),reward_profile=spec['profile'],directory=reporter.directory/'native_envs')
    else:env=env_class(args.num_envs,args.seed,training=False,low_noise=not args.no_low_noise,command=command,episode_seconds=getattr(args,'episode_seconds',15.))
    atomic_json(reporter.directory/'environment_spec.json',env.physics_config)
    start=time.perf_counter();rewards=[];lift_events=0;transport_events=0;resets=0;executed=0;uncommanded_displacement_events=0
    held=np.zeros(args.num_envs);lifted=np.zeros(args.num_envs,dtype=bool);transported=np.zeros(args.num_envs,dtype=bool)
    uncommanded=np.zeros(args.num_envs,dtype=bool)
    trace=[];video_writer=None;render_error=None;image=None;video=None;initial_xy=np.array([d.xpos[env.box_id,:2].copy() for d in env.data])
    def lower_fn(lowobs): return backend.predict(lower,torch.from_numpy(lowobs.reshape(-1,45))).numpy()
    try:
        if args.render:
            try:
                frame=env.render();Image.fromarray(frame).save(reporter.directory/'scene.png');image='scene.png'
                import imageio.v2 as imageio
                video_writer=imageio.get_writer(reporter.directory/'evaluation.mp4',fps=50/args.render_every,codec='libx264',quality=7,macro_block_size=2)
                video='evaluation.mp4'
            except Exception as error:
                render_error=str(error);video_writer=None;video=None
        actor,critic=env.observations()
        for step in range(args.steps):
            actions=backend.predict(policy.actor,torch.from_numpy(actor.reshape(-1,52)))
            actor,critic,reward,terminated,truncated,info=env.step(actions.numpy(),lower_fn)
            executed=step+1;rewards.append(float(reward.mean()))
            for e,d in enumerate(env.data):
                supported=d.xpos[env.box_id,2]>.08 and np.all(env.contact_forces[e]>=.1)
                held[e]=held[e]+.02 if supported else 0
                if held[e]>=.5 and not lifted[e]: lift_events+=1;lifted[e]=True
                displacement=d.xpos[env.box_id,:2]-initial_xy[e]
                world_velocity=quat_matrix(d.xquat[env.box_id])@np.array([args.vx,args.vy,0.])
                if held[e]>=.5 and commanded_transport(displacement,world_velocity) and not transported[e]:
                    transport_events+=1;transported[e]=True
                if held[e]>=.5 and np.linalg.norm(command[:2])<1e-9 and np.linalg.norm(displacement)>.1 and not uncommanded[e]:
                    uncommanded_displacement_events+=1;uncommanded[e]=True
            if video_writer is not None and step%args.render_every==0: video_writer.append_data(env.render())
            if step%10==0 or step+1==args.steps:
                point={'step':step+1,'mean_reward':float(reward.mean()),**env.state_summary()};trace.append(point)
                reporter.metric(point);reporter.progress('물리 평가 / 정책 추론',step+1,args.steps,physics=point)
            ids=np.flatnonzero(terminated|truncated)
            if len(ids) and step+1<args.steps:
                resets+=len(ids);actor,critic=env.reset(ids)
                held[ids]=0;lifted[ids]=False;transported[ids]=False
                uncommanded[ids]=False
                for e in ids: initial_xy[e]=env.data[e].xpos[env.box_id,:2]
        if args.render and render_error is None:
            Image.fromarray(env.render()).save(reporter.directory/'scene.png')
    finally:
        if video_writer is not None: video_writer.close()
        physics=env.state_summary();env.close()
    atomic_json(reporter.directory/'trajectory_summary.json',trace)
    return reporter.finish({'physics_engine':getattr(args,'physics_engine','mujoco'),'checkpoint':str(args.checkpoint) if args.checkpoint else 'original_pretrained','reward_profile':spec['profile'],'seed':args.seed,'num_envs':args.num_envs,'executed_steps':executed,'simulated_seconds_per_env':executed*.02,'mean_reward':float(np.mean(rewards)),'episode_resets':resets,'lift_events':lift_events,'transport_events':transport_events,'commanded_transport_events':transport_events,'uncommanded_displacement_events':uncommanded_displacement_events,'command':command,'success_definition':'box body origin z >.08m, both pads contact >=.1N for .5s; transport adds >.1m XY projection in the active planar command direction; stationary drift is reported separately; origin z differs from lowest corner when tilted','physics':physics,'backend_statistics':backend.statistics(),'wall_seconds':time.perf_counter()-start,'image':image,'video':video,'render_error':render_error,'video_fps':50/args.render_every if video else None,'original_paper_success_rate_verified':False})
