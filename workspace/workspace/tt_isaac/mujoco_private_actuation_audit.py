"""Audit original-C force equality and quantify the removed transmission rounding."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    folder=DATA/'decplm/mujoco-adaptive/private-actuation-v1';path=folder/'audit.json';n=read_json(folder/'native-v2.json');r=read_json(folder/'reference.json')
    if path.exists():raise FileExistsError('Preserve private actuation audit')
    assert n['passed'] and closed(n['sources_sha256']) and r['passed'] and n['trace_allocation_tracking'] and n['environments']==1280 and n['independent_original_c_verified'] and not n['physics_cpu_fallback']
    assert n['records']==[dict(batch_size=b,steps=64,environments=b*64,replays=64,bit_exact_c_float32=True,private_state_unchanged=True) for b in (4,16)]
    sources={**n['sources_sha256'],str(folder/'native-v2.json'):digest(folder/'native-v2.json'),str(Path(__file__)):digest(__file__)}
    with np.load(folder/'metadata.npz') as z:real=z['real'][:288].reshape(36,8);flags=z['flags'][:72].reshape(36,2)
    changed=0;maximum=0.;forces=0
    for b in (4,16):
        p=folder/f'native-{b}.npz';assert digest(p)==n['sources_sha256'][str(p)];sources[str(p)]=digest(p)
        with np.load(p) as z:actual={k:z[k].copy() for k in z.files}
        for step,row in enumerate(r['records']):
            with np.load(folder/row['file']) as z:
                for key in ('force','generalized'):assert actual[key][step].tobytes()==z[key][:b].astype('float32').tobytes()
                control=z['ctrl'][:b].astype('float64');control=np.where(flags[:,0],np.clip(control,real[:,4],real[:,5]),control)
                length=z['length'][:b].astype('float32').astype('float64');velocity=z['velocity'][:b].astype('float32').astype('float64')
                old=real[:,0]*control+(real[:,1]+real[:,2]*length+real[:,3]*velocity);old=np.where(flags[:,1],np.clip(old,real[:,6],real[:,7]),old).astype('float32')
                expected=z['force'][:b].astype('float32');changed+=int(np.count_nonzero(old!=expected));maximum=max(maximum,float(abs(old-expected).max()));forces+=old.size
    assert changed>0 and maximum>0
    write_json(path,dict(passed=True,sources_sha256=sources,environments=1280,batch_sizes=[4,16],trace_replays=[64,64],unit_gear_hinge_actuators=36,bit_exact_c_float32=True,private_state_unchanged=True,trace_allocation_tracking=True,old_transmission_rounding_changed_force_values=changed,force_values=forces,maximum_removed_force_difference=maximum,complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Unit-gear nominal hinge force evaluation only; integrated trajectory accuracy is separate',checked_at=now()))
    print('PRIVATE_ACTUATION_AUDIT_PASS',changed,forces,maximum)

if __name__=='__main__':main()
