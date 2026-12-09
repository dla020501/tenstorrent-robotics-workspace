"""Check saved native narrowphase outputs across the source speculative range."""
import itertools

import numpy as np

from .storage import DATA, read_json, write_json, now
from .decplm_parameter_world import digest


def check(groups=('g4','g113')):
    root=DATA/'decplm'
    report=dict(passed=False,groups=[],source_contact_distance_m=.04,
        sdk_collision_equivalence_verified=False,speculative_witness_completeness_verified=False,
        scope='Saved native narrowphase versus CPU source across expanded contact range, including actual failing geometry')
    for group in groups:
        directory=root/'contacts'/group
        native=read_json(root/f'component-contact-{group}-metal.json',{})
        if not native.get('passed') or native.get('graph_sha256')!=digest(directory/'codegen/graph_0/main.py'):
            raise ValueError('Require actual checked native narrowphase: '+group)
        slots=native['contact_slots']//native['geometry_pairs'];cases=[]
        for fixture in read_json(directory/'contract-cpu.json')['fixtures']:
            case=fixture['case']
            with np.load(directory/f'actual-{case}.npz') as a:actual=[a[str(i)] for i in range(3)]
            with np.load(directory/f'reference-{case}.npz') as a:expected=[a[str(i)] for i in range(3)]
            maximum=np.zeros(3);active=0
            np.testing.assert_allclose(actual[0],expected[0],rtol=0,atol=1e-4)
            for start in range(0,len(actual[0]),slots):
                a=np.flatnonzero(actual[0][start:start+slots]<.04)+start
                b=np.flatnonzero(expected[0][start:start+slots]<.04)+start
                if len(a)!=len(b):raise AssertionError('Expanded native contact count changed')
                if not len(a):continue
                distances=np.linalg.norm(actual[1][a,None]-expected[1][None,b],axis=-1)
                permutation=min(itertools.permutations(range(len(b))),key=lambda p:max(distances[j,k] for j,k in enumerate(p)))
                b=b[list(permutation)]
                for i in range(3):
                    np.testing.assert_allclose(actual[i][a],expected[i][b],rtol=0,atol=1e-4)
                    maximum[i]=max(maximum[i],float(abs(actual[i][a]-expected[i][b]).max()))
                active+=len(a)
            cases.append(dict(case=case,contacts_in_source_range=active,max_errors=maximum.tolist(),
                actual_sha256=digest(directory/f'actual-{case}.npz'),reference_sha256=digest(directory/f'reference-{case}.npz')))
        report['groups'].append(dict(group=group,passed=True,cases=cases,native_report_sha256=digest(root/f'component-contact-{group}-metal.json')))
    report.update(passed=True,checked_at=now())
    write_json(root/'tgs-island/expanded-geometry.json',report)
    return report


if __name__=='__main__':
    check()
