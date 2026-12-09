from pathlib import Path
import shutil
o=Path('/data/s2/minseok/fp32-nov29/policies-c')
d=Path(__file__).parent
for name in ('records','weights','logs','videos'):
 (d/name).mkdir(exist_ok=True)
for name in ('common.py','vector_backend.py','human_motion_env.sh','human_motion_sim.py','dex_sim.py','flow_roll.py','flow_simenv.sh','flow_physics.py','sim_eval.py','sim.py','libero_client.py','capture_video.py'):
 shutil.copy2(o/name,d/name)
for name in ('human-motion','vendor'):
 (d/name).symlink_to(o/name,target_is_directory=True) if not (d/name).exists() else None
shutil.copy2('/workspace/workspace/outputs/vla-web/dist/brief/evidence/x8-linkcheck.py',d/'linkcheck.py')
w=(o/'worker.py').read_text().replace('    with Listener(path)', """    from linkcheck import check
    (root/'active-device.json').write_text(json.dumps(check(),indent=2))
    with Listener(path)""")
(d/'worker.py').write_text(w)
a=(o/'dex.py').read_text()
a=a.replace('[(47,24),(47,68),(48,42)]','[(47,24),(47,68),(48,42)]+[(48,t) for t in (0,64,128,192,256,320)]')
j=a.index('    cross={}')
a=a[:j]+'''    # Evaluate every checkpoint with identical CPU arithmetic and noise. The six
    # action windows from episode 48 do not overlap one another.
    heldout={}
    for label,checkpoint in [('initial',init),('cpu',weights['cpu']),('tt',weights['tt'])]:
        head.load_state_dict(checkpoint);be.enabled=False
        heldout[label]=[]
        with torch.no_grad():
            for i,t in enumerate((0,64,128,192,256,320),3):
                estimate=predict(i);reference=samples[i][0][:,:H]
                heldout[label].append(dict(episode=48,start=t,noise_loss=loss(i).item(),
                                           normalized_action_mae=metric(estimate,reference)['mae']))
    save(n+'-independent',dict(heldout=heldout,initial_sha256=digest(init),
         steps=2,learning_rate=.0001,train_episode=47,train_frames=[24,68],
         changed=history,device_calls=dict(be.counts)))
'''+a[j:]
(d/'dex.py').write_text(a)
a=(o/'edge_train.py').read_text().replace('[(8,24),(9,48),(46,32)]','[(8,24),(9,48),(46,32)]+[(ep,32) for ep in (0,1,2,3,4,5,6,7,10,11,12,13)]')
j=a.index('cross={}')
a=a[:j]+'''heldout={}
for label,checkpoint in [('initial',initial),('cpu',trained['cpu']),('tt',trained['tt'])]:
    head.load_state_dict(checkpoint);be.enabled=False;heldout[label]=[]
    with torch.no_grad():
        for i,ep in enumerate((0,1,2,3,4,5,6,7,10,11,12,13),3):
            logits=forward(i,False)[:,tok.vocab_size-256:tok.vocab_size]
            truth=rows[i][2]-(tok.vocab_size-256)
            prediction=logits.argmax(-1); correct=int((prediction==truth).sum())
            heldout[label].append(dict(demo=ep,frame=32,teacher_forced_ce=forward(i).item(),
                decoded_token_matches=correct,mean_absolute_bin_error=(prediction-truth).abs().float().mean().item()))
save('edge-independent',dict(heldout=heldout,initial_sha256=digest(initial),
     steps=2,learning_rate=.0001,train_demos=[8,9],changed=r,device_calls=dict(be.counts)))
'''+a[j:]
(d/'edge_train.py').write_text(a)
# A blind tracking experiment, with both pre/post evaluated by the exact same policy path.
a=(o/'human_motion.py').read_text().replace('for frame in (30,80):','for frame in (10,30,60,80,105):').replace("for tr,dev in [('cpu','cpu'),('cpu','tt'),('tt','cpu'),('tt','tt')]:","for tr,dev in [('initial','cpu'),('cpu','cpu'),('tt','cpu')]:").replace('head.load_state_dict(saved[tr]);last=','head.load_state_dict(initial if tr==\'initial\' else saved[tr]);last=')
(d/'human_motion.py').write_text(a)
