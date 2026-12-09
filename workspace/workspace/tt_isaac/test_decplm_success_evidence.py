"""Task credit cannot come from CPU references, live flags or unrelated audits."""
from copy import deepcopy

from .decplm_status import verified_nominal_runs
from .decplm_task_metrics import SUCCESS_CONTRACT
from .jax_coupled_drive import POLICY


def native_evidence():
    return {'id':'actual-native','state':'finished','task_success':True,
            'physics_backend':'native-ttnn','policy_backend':'native-ttnn',
            'physics_cpu_fallback':False,'model_profile':'source_nominal',
            'robots':2,'actuators':36,'controls':750,'success_contract':SUCCESS_CONTRACT,
            'trajectory_audit':{'passed':True,'task_success':True,'source_run':'actual-native',
                                'controls':750,'success_contract':SUCCESS_CONTRACT,
                                'physics_contract':{'implicit_drive':POLICY}}}


def test_native_task_requires_stopped_matching_independent_evidence():
    job=native_evidence()
    assert verified_nominal_runs([job])==['actual-native']
    for key,value in [('state','running'),('state','failed'),('policy_backend','numpy-reference'),
                      ('physics_backend','ovphysx-cpu-reference'),('physics_cpu_fallback',True),
                      ('model_profile','reduced'),('robots',1),('actuators',12),
                      ('success_contract','legacy-payload-root-height')]:
        changed=deepcopy(job);changed[key]=value
        assert verified_nominal_runs([changed])==[],key
    for key,value in [('passed',False),('task_success',False),('source_run','different-run'),
                      ('controls',24),('success_contract','legacy-payload-root-height'),
                      ('physics_contract',{'implicit_drive':'legacy-clipped-implicit'})]:
        changed=deepcopy(job);changed['trajectory_audit'][key]=value
        assert verified_nominal_runs([changed])==[],key
    unverified=deepcopy(job);unverified.pop('trajectory_audit')
    assert verified_nominal_runs([unverified])==[]


def test_successful_cpu_reference_never_grants_native_task_credit():
    reference={'state':'finished','reference_task_success':True,'task_success':False,
               'physics_backend':'ovphysx-cpu-reference','controls':750}
    assert verified_nominal_runs([reference])==[]
