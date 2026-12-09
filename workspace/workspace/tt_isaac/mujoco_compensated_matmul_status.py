"""Expose isolated matrix precision evidence without promoting physics support."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def status(root):
    folder=Path(root)/'compensated-matmul-v1';a=read_json(folder/'audit.json',{});script=ROOT/'tt_isaac/mujoco_compensated_matmul_audit.py'
    verified=bool(a.get('passed') and a.get('sources_sha256',{}).get(str(script))==digest(script) and closed(a.get('sources_sha256')))
    if verified:
        try:
            assert a['physics_verified'] is False and a['physics_integration_approved'] is False and a['cpu_speedup_verified'] is False
            assert a['product_cases']==36 and a['environment_products']==144
            assert [(r['start'],r['product']) for r in a['records']]==[(s,k) for s in range(0,33,4) for k in ('mass_acc','jac_acc','reaction','weighted_gram')]
            errors={k:max(r['errors'][k]['maximum_scaled_error'] for r in a['records']) for k in ('plain','compensated','pairwise_fp32')}
            assert errors==a['maximum_scaled_error'] and all(v>=0 for v in errors.values())
            regressions=sum(r['errors']['compensated']['maximum_scaled_error']>r['errors']['pairwise_fp32']['maximum_scaled_error'] for r in a['records']);assert regressions==a['error_regression_cases']
        except (AssertionError,KeyError,TypeError,ValueError):verified=False
    return dict(evidence_verified=verified,product_cases=36 if verified else 0,environment_products=144 if verified else 0,maximum_scaled_error=a.get('maximum_scaled_error') if verified else None,error_regression_cases=a.get('error_regression_cases') if verified else None,physics_verified=False,physics_integration_approved=False,cpu_speedup_verified=False,scope='Isolated saved-input matrix products only; six-product BF16 compensation not adopted in the physics solver')
