"""Check precision diagnostic provenance and cross-probe consistency."""
from pathlib import Path
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    folder=DATA/'decplm/mujoco-adaptive/batch16-control-stage-v2';path=folder/'precision-audit.json'
    if path.exists():raise FileExistsError('Preserve audit')
    sources={str(Path(__file__)):digest(__file__)}
    a=read_json(folder/'precision-probe.json');b=read_json(folder/'mixed-probe-v2.json')
    for name,value in [('precision-probe.json',a),('mixed-probe-v2.json',b)]:
        assert value['passed'] and closed(value['sources_sha256'])
        sources.update(value['sources_sha256']);sources[str(folder/name)]=digest(folder/name)
    assert b['dtypes_verified'] and len(a['records'])==len(b['records'])==80
    assert len({(r['step'],r['lane']) for r in b['records']})==80
    assert not a['trajectory_accuracy_verified'] and not b['trajectory_accuracy_verified']
    for x,y in zip(a['records'],b['records']):
        assert (x['step'],x['lane'])==(y['step'],y['lane'])
        assert x['velocity_errors']['double_newton']==y['modes']['all64']['velocity_error']
        assert all(v['converged'] and 1<=v['iterations']<=50 for v in y['modes'].values())
    modes=list(b['records'][0]['modes'])
    maxima={k:max(r['modes'][k]['velocity_error'] for r in b['records']) for k in modes}
    selected=[r for r in b['records'] if (r['step'],r['lane']) in ((35,2),(39,2),(44,6),(61,2),(62,2))]
    write_json(path,dict(passed=True,checked_at=now(),sources_sha256=sources,environments=80,variants=5,dtype_checks=True,full_double_cross_probe_exact=True,all_converged_within_original_bound=True,max_local_velocity_error=maxima,selected=selected,trajectory_accuracy_verified=False,cpu_speedup_verified=False,scope='Diagnostic only. Full FP64 Newton reduces selected local errors; no production change or complete trajectory proof.',excluded='mixed-probe.json implicitly promoted FP32 search via default x64 constants; superseded by dtype-checked v2'))
    print('PRECISION_AUDIT_PASSED',maxima,flush=True)

if __name__=='__main__':main()
