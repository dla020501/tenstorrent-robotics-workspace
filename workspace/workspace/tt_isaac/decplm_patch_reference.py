"""Verify persistent patches on the complete original task's recorded contacts."""
import copy
from pathlib import Path
import traceback

import numpy as np

from .storage import DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from . import physx_friction_patches as port
from . import physx_patch_oracle as original


def poses_identity():
    return np.array([[0,0,0,0,0,0,1],[0,0,0,0,0,0,1]],np.float32)


def contacts(points, *, normals=(0,0,1), separation=0., coefficients=(.5,.4,0.), flags=0):
    points = np.asarray(points,dtype=np.float32).reshape(-1,3)
    c = np.zeros((len(points),11),np.float32); c[:,:3]=points; c[:,3:6]=normals
    c[:,6]=separation; c[:,7:10]=coefficients; c[:,10]=flags
    return c


def checked_reference(directory=None):
    directory = Path(directory or DATA/'decplm/tgs-contact')
    report = read_json(directory/'reference.json',{})
    if not (report.get('passed') and report.get('full_scene_steps')==8 and report.get('source_behavior_cases',0)>=15):
        raise ValueError('Require complete full-scene and source-behavior patch evidence')
    for path, sha in report['inputs_sha256'].items():
        if not Path(path).is_file() or digest(path)!=sha: raise ValueError('Patch evidence input changed: '+path)
    for name, sha in report['fixtures_sha256'].items():
        if not (directory/name).is_file() or digest(directory/name)!=sha: raise ValueError('Patch fixture changed: '+name)
    return report


def reference():
    import mujoco
    root = DATA/'decplm'; directory=root/'tgs-contact'; directory.mkdir(exist_ok=True)
    report = dict(state='checking',passed=False,checked_at=now(),cases=[],full_scene=[],
        native_execution_verified=False,patch_task_runtime_verified=False,complete_physx_tgs_verified=False,
        task_success=False,original_isaac_narrowphase_equivalence=False,
        scope='Pinned source friction-patch memory/correlation/anchor preparation over all original manager slots; CPU only, no runtime/TGS/task equivalence')
    path = directory/'reference.json'; write_json(path,report)
    inputs = [Path(__file__),Path(port.__file__),Path(original.__file__),root/'runtime/schema.json',
              root/'runtime/initial.npz',root/'interval-wrenches/connected/native.json',
              root/'interval-wrenches/connected/validation.json',root/'interval-wrenches/connected/properties.mjb']
    manifest=directory/'upstream-physx-5.4.2/sources.json'
    inputs += [manifest]+[manifest.parent/name for name in read_json(manifest)]
    inputs += [root/f'interval-wrenches/connected/step-{i}.npz' for i in range(8)]
    # Coefficients used below are already sealed against original C++.
    material_report=read_json(root/'materials/reference.json',{})
    if not material_report.get('passed'): raise ValueError('Require full-scene source material evidence')
    inputs += [root/'materials/reference.json',root/'materials/pairs-1.npz']
    report['inputs_sha256']={str(p):digest(p) for p in inputs}
    fixtures=[]
    try:
        lib, report['cpp_oracle'] = original.build(directory)
        max_error=0.
        def check(name,c,poses,cache=(),settings=None,save=False):
            nonlocal max_error
            settings=settings or {}
            actual=port.prepare(c,poses,cache,**settings)
            expected=original.prepare(lib,c,poses,cache,**settings)
            assert actual.overflow==expected['overflow'],name+' overflow'
            assert actual.reused==expected['reused'],name+' reused'
            assert len(actual.contacts)==expected['contact_patch_count'],name+' contact patches'
            np.testing.assert_array_equal(actual.membership(len(c)),expected['membership'],err_msg=name+' membership')
            a,b=actual.packed(),expected['packed']
            np.testing.assert_allclose(a,b,atol=2e-6,rtol=2e-6,err_msg=name)
            error=float(np.max(np.abs(a-b))) if a.size else 0.; max_error=max(max_error,error)
            row=dict(name=name,passed=True,contacts=len(c),patches=len(actual.patches),reused=actual.reused,
                     anchors=sum(p.count for p in actual.patches),overflow=actual.overflow,max_abs_error=error)
            if save:
                filename=f'case-{len(fixtures):03d}.npz'
                np.savez(directory/filename,contacts=c,poses=poses,
                         previous=np.array([p.values for p in cache],np.float32).reshape(-1,28),
                         settings=np.array([settings.get('correlation_distance',.025),settings.get('friction_offset',.04),
                                            settings.get('rest_distance',0.),settings.get('disable_strong',False)],np.float32),
                         expected=b,membership=expected['membership'])
                fixtures.append(filename); row['file']=filename
            return actual,row

        poses=poses_identity(); square=contacts([[-.1,-.1,0],[.1,-.1,0],[.1,.1,0],[-.1,.1,0]])
        first,row=check('new_square_patch',square,poses,save=True);report['cases'].append(row)
        cache=first.cookie()
        second,row=check('retained_two_anchors',square,poses,cache,save=True);report['cases'].append(row)
        assert second.reused==1 and second.patches[0].count==2
        for name,offset,reused in [('tangential_spring_retained',[.2,0,0],1),
                                  ('normal_gap_inside',[0,0,.024],1),('normal_gap_boundary',[0,0,.025],0),
                                  ('normal_gap_outside',[0,0,.026],0)]:
            moved=poses.copy();moved[1,:3]+=offset
            result,row=check(name,square,moved,cache,save=True);report['cases'].append(row);assert result.reused==reused
        for name,mutate,settings in [('broken_patch',lambda p:p.values.__setitem__(0,1),{}),
                                     ('disable_strong_material',lambda p:p.values.__setitem__(1,2),{}),
                                     ('disable_strong_pair',lambda p:None,{'disable_strong':True})]:
            modified=copy.deepcopy(cache);mutate(modified[0])
            result,row=check(name,square,poses,modified,settings,save=True);report['cases'].append(row);assert result.reused==0
        one,row=check('one_anchor_new',square[:1],poses,save=True);report['cases'].append(row)
        _,row=check('one_anchor_grows',square,poses,one.cookie(),save=True);report['cases'].append(row)
        tiny=contacts([[0,0,0],[.001,0,0]])
        clustered,_=check('cluster_setup',tiny,poses)
        result,row=check('clustered_cached_anchors_rebuilt',square,poses,clustered.cookie(),save=True)
        report['cases'].append(row);assert result.patches[0].count==2
        assert np.linalg.norm(result.patches[0].values[12:15]-result.patches[0].values[15:18])>.1
        separated= square.copy();separated[:,6]=.04
        result,row=check('strict_friction_offset',separated,poses,save=True);report['cases'].append(row)
        assert not any(p.count for p in result.patches)
        result,row=check('offset_plus_rest_distance',separated,poses,settings={'rest_distance':.001},save=True)
        report['cases'].append(row);assert result.patches[0].count==2
        changed=square.copy();changed[:,7]=.7
        result,row=check('coefficient_change_replaces_cookie',changed,poses,cache,save=True);report['cases'].append(row)
        assert len(result.patches)==2 and len(result.cookie())==1
        _,row=check('no_contacts_drop_cookie',square[:0],poses,cache,save=True);report['cases'].append(row)
        linked=square.copy();linked[:,7]=[.5,.6,.5,.6]
        _,row=check('nonconsecutive_patch_prepend_order',linked,poses,save=True);report['cases'].append(row)
        mixed_flags=square.copy();mixed_flags[:,10]=[0,2,0,2]
        _,row=check('contact_run_ignores_later_flags',mixed_flags,poses,save=True);report['cases'].append(row)
        rotated=poses.copy();rotated[1,3:]=[.1,0,0,np.sqrt(.99)]
        result,row=check('relative_normal_rotation_discards_cache',square,rotated,cache,save=True)
        report['cases'].append(row);assert result.reused==0
        overflow=contacts(np.zeros((64,3)));overflow[:,7]=np.arange(64)+1
        result,row=check('source_32_patch_overflow_reported',overflow,poses,save=True);report['cases'].append(row)
        assert result.overflow and len(result.patches)==32 and np.sum(result.membership(64)<0)==32
        # All 64 slots with material/normal runs, rigid rotations and old cookies.
        rng=np.random.default_rng(932)
        for case in range(30):
            q=rng.normal(size=(2,4));q/=np.linalg.norm(q,axis=1)[:,None]
            p=np.c_[rng.normal(size=(2,3)),q].astype(np.float32)
            c=contacts(rng.normal(size=(64,3))*.1)
            c[:,3:6]=np.eye(3)[rng.integers(0,3,64)]
            c[:,7:9]=rng.integers(1,4,(64,2))*.2
            c[:,6]=rng.uniform(-.01,.06,64)
            state,row=check(f'random64-{case}',c,p,save=True);report['cases'].append(row)
            _,row=check(f'random64-cached-{case}',c,p,state.cookie(),save=True);report['cases'].append(row)
        report['source_behavior_cases']=len(report['cases'])

        m=mujoco.MjModel.from_binary_path(str(root/'interval-wrenches/connected/properties.mjb'))
        d=mujoco.MjData(m); schema=read_json(root/'runtime/schema.json')
        with np.load(root/'runtime/initial.npz') as initial:
            pairs=initial[str(schema['names']['contact.geom'])].astype(np.int32)
        keys, inverse=np.unique(pairs,axis=0,return_inverse=True)
        indices=[np.where(inverse==i)[0] for i in range(len(keys))]
        assert max(map(len,indices))<=64
        with np.load(root/'materials/pairs-1.npz') as a: coefficients=a['full_reference'].copy()
        assert coefficients.shape==(len(pairs),3)
        body_ids=m.geom_bodyid[keys][:,::-1] # A=geom2, B=geom1 for native frame convention
        cookies=[[] for _ in keys]; original_cookies=[[] for _ in keys]
        report.update(manager_count=len(keys),pair_slots=len(pairs),model_bodies=m.nbody,model_geoms=m.ngeom,
                      full_scene_input='Existing native forced connected8 recording; numeric fixture from actual lift pose, no task/TGS credit',
                      contact_selection='Native signed separation < 1e-5m original authored contact offset; no PhysX narrowphase equivalence',
                      com_frames='Independent C MuJoCo kinematics at recorded before.qpos; body A=geom2, B=geom1')
        for step in range(8):
            if step==4: cookies=[[] for _ in keys];original_cookies=[[] for _ in keys]
            with np.load(root/f'interval-wrenches/connected/step-{step}.npz') as s:
                d.qpos[:]=s['before.qpos'];mujoco.mj_fwdPosition(m,d)
                all_contacts=np.c_[s['contact.pos'],s['contact.frame'][:,0,:],s['contact.dist'],coefficients,np.zeros(len(pairs))].astype(np.float32)
            all_poses=np.c_[d.xipos,d.xquat] # replace quaternion below: COM orientation, not actor frame
            q=np.empty((m.nbody,4))
            for i in range(m.nbody):mujoco.mju_mat2Quat(q[i],d.ximat[i])
            all_poses[:,3:]=q[:,[1,2,3,0]]
            passed=active=anchors=reused=0
            for manager,slots in enumerate(indices):
                active_slots=slots[all_contacts[slots,6]<np.float32(1e-5)]
                c=all_contacts[active_slots];p=all_poses[body_ids[manager]].astype(np.float32)
                actual,row=check(f'full-{step}-manager-{manager}',c,p,cookies[manager])
                expected=original.prepare(lib,c,p,original_cookies[manager])
                # Independent source state advances from its own prior output.
                np.testing.assert_allclose(actual.packed(),expected['packed'],atol=2e-6,rtol=2e-6)
                assert not actual.overflow
                if len(c):
                    active+=1; anchors+=sum(x.count for x in actual.patches);reused+=actual.reused
                    if step<2:
                        _,saved=check(f'full-{step}-manager-{manager}',c,p,cookies[manager],save=True)
                        report.setdefault('full_scene_fixtures',[]).append(dict(manager=manager,step=step,**saved))
                cookies[manager]=actual.cookie();original_cookies[manager]=expected['cookie'];passed+=1
            entry=dict(step=step,passed=True,checked_managers=passed,active_managers=active,anchors=anchors,reused=reused)
            report['full_scene'].append(entry);print('FULL_SOURCE_PATCH_STEP',entry,flush=True)
        report.update(state='checked',passed=True,full_scene_steps=8,max_abs_error=max_error,
                      fixtures_sha256={name:digest(directory/name) for name in fixtures})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:write_json(path,{**report,'checked_at':now()})
    checked_reference(directory)
    print('FULL_SOURCE_PATCH_REFERENCE_PASS',report['manager_count'],report['source_behavior_cases'],max_error,flush=True)
    return report


if __name__=='__main__':reference()
