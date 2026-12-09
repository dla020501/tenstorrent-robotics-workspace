"""Independent product accuracy audit; explicitly not a physics acceptance gate."""
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def pairwise(left,right):
    product=left[..., :, :,None]*right[...,None,:,:]
    width=product.shape[-2];padded=1<<(width-1).bit_length();pads=[(0,0)]*product.ndim;pads[-2]=(0,padded-width);product=np.pad(product,pads)
    while product.shape[-2]>1:
        half=product.shape[-2]//2;product=product[...,:half,:]+product[...,half:,:]
    return product[...,0,:]


def main():
    folder=DATA/'decplm/mujoco-adaptive/compensated-matmul-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve matrix precision audit')
    n=read_json(folder/'native.json');assert n['passed'] and n['state']=='checked' and n['trace_allocation_tracking'] and closed(n['sources_sha256'])
    assert [(r['start'],r['product']) for r in n['records']]==[(s,k) for s in range(0,33,4) for k in ('mass_acc','jac_acc','reaction','weighted_gram')]
    sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)};records=[]
    for row in n['records']:
        p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
        with np.load(p) as a:
            left=a['left'];right=a['right'];assert left.dtype==right.dtype==np.float32
            ref=left.astype('float64')@right.astype('float64');scale=abs(left.astype('float64'))@abs(right.astype('float64'));np.testing.assert_allclose(a['expected'],ref,rtol=1e-12,atol=1e-12);np.testing.assert_allclose(a['scale'],scale,rtol=1e-12,atol=1e-12)
            errors={}
            for label in ('plain','compensated','pairwise_fp32'):
                actual=pairwise(left,right) if label=='pairwise_fp32' else a[label];assert actual.shape==ref.shape and np.isfinite(actual).all()
                error=abs(actual-ref);errors[label]=dict(maximum_absolute_error=float(error.max()),maximum_scaled_error=float((error/np.maximum(scale,1e-30)).max()))
                if label!='pairwise_fp32':
                    for key,value in errors[label].items():np.testing.assert_allclose(row['metrics'][label][key],value,rtol=1e-9,atol=1e-12)
            records.append(dict(start=row['start'],product=row['product'],errors=errors,compensated_error_exceeds_pairwise=errors['compensated']['maximum_scaled_error']>errors['pairwise_fp32']['maximum_scaled_error']))
    for name in ('diagnostic.json','precision-probe.json','precision-probe-signed.json','accumulation-probe.json'):
        p=folder/name;a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);sources.update(a['sources_sha256']);sources[str(p)]=digest(p)
        for row in a['records']:
            if 'file' in row:
                output=folder/row['file'];assert digest(output)==row['sha256'];sources[str(output)]=digest(output)
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,product_cases=36,environment_products=144,error_regression_cases=sum(r['compensated_error_exceeds_pairwise'] for r in records),maximum_scaled_error={k:max(r['errors'][k]['maximum_scaled_error'] for r in records) for k in ('plain','compensated','pairwise_fp32')},physics_verified=False,physics_integration_approved=False,cpu_speedup_verified=False,scope='Audit confirms isolated product measurements; six-product compensation remains less accurate than existing FP32 pairwise equations, and full solver/trajectory were not run',checked_at=now()));print('MATRIX_PRECISION_AUDIT_PASS',sum(r['compensated_error_exceeds_pairwise'] for r in records),'/36 error regressions')


if __name__=='__main__':main()
