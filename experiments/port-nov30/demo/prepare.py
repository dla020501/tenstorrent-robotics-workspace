"""Build independent copies of the Nov 29 four policy entrypoints for the Nov 30 held-out and rollout controls."""
from pathlib import Path
import shutil
D=Path(__file__).resolve().parent
S=Path('/data/s2/minseok/fp32-nov29/vla-libero')
T=S.parent/'tasks'
for directory in ('results','logs','clips'): (D/directory).mkdir(exist_ok=True)
for directory in ('src','downloads','tokens'):
 if not (D/directory).exists(): (D/directory).symlink_to((S/directory).resolve())
for file in ('sim_eval.py','record.py','libero_client.py'):shutil.copyfile(S/file,D/file)
sim=(S/'sim.py').read_text().replace('import pathlib,sys','import pathlib,sys,os').replace('get_task_init_states(0)[0]',"get_task_init_states(0)[int(os.environ['INIT_ID'])]")
(D/'sim.py').write_text(sim)
shutil.copyfile(T/'vector_backend.py',D/'vector_backend.py')
worker=(T/'worker.py').read_text()
worker=worker.replace('            c.send(val)',"""            from hardware import attest_worker
            attest_worker(root)
            c.send(val)""")
(D/'worker.py').write_text(worker)
for model in ('adapter_torch','pi0_torch','oft_torch','merge_tall'):
 s=(S/(model+'.py')).read_text().replace(str(S/'results'),str(D/'results'))
 s=s.replace('import collections','import collections\nfrom audit import select_device, release_device, record_update, write_summary')
 ids='[(8,24),(9,48),(46,32)]' if model!='merge_tall' else '[(8,24),(9,48),(11,32)]'
 # 8 new independent trajectories plus exactly one old held-out point.
 s=s.replace(ids,ids+'+[(12,16),(16,24),(20,32),(24,40),(28,48),(32,56),(36,64),(40,72)]')
 s=s.replace('range(3)','range(len(samples))').replace('assert len(cached)==3','assert len(cached)==len(samples)')
 header="for mode in ['cpu','tt']:" if 'for mode in [' in s else "for mode in ('cpu','tt'):"
 s=s.replace(header,header+"\n    if mode=='tt':select_device()")
 cut=s.index("for tr,ev in [('cpu'")
 before, after=s[:cut],s[cut:]
 train_end=before.index("d=before['cpu']-before['tt']")
 initial='init' if model=='pi0_torch' else 'initial'
 before=before[:train_end]+f'''    record_update(res,mode,{initial},params[mode])
    if mode=='tt': release_device(be)
'''+before[train_end:]+f'write_summary("{model}",res)\n'
 after=after.replace("for tr,ev in [('cpu','cpu'),('tt','tt'),('cpu','tt'),('tt','cpu')]:",f'''params['base']={initial}
for event in os.environ.get('ROLLOUT_PLAN','').split():
    tr,ev,init_id=event.split('/')
    os.environ['INIT_ID']=init_id
    if ev=='tt':select_device()
''')
 # avoid duplicate historic names during fresh controls.
 after=after.replace("+'-'+ev", "+'-'+ev+'-init'+init_id").replace("dict(train=tr,eval=ev,", "dict(train=tr,eval=ev,init_id=int(init_id),")
 after=after.replace('be.close()',f"""    if ev=='tt': release_device(be)
    write_summary("{model}",res)
be.close()
""")
 (D/(model+'.py')).write_text(before+after)
