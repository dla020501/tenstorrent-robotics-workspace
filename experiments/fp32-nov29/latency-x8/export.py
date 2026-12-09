"""Freeze public CPU/PCIe x8/x1 reports, recording which controls are contemporaneous."""
import csv,json,statistics
from pathlib import Path
D=Path(__file__).resolve().parent
O=D.parent/'latency-survey'
site=Path('/workspace/workspace/outputs/vla-web/dist/brief/evidence')
def read(root,f): return json.loads((root/f).read_text())
def pairs(d,us=False):
    unit='us' if us else 'ms'
    return [d[f'p{q}_{unit}']/(1000 if us else 1) for q in (50,95)]
def fmt(data,fields):
    return {p: data[k] for p,k in fields.items()}
def cases(root,native_name='native/results.json',att_name='attention/measurements.json'):
    native=read(root,native_name)['results']
    rows={}
    for k,v in native.items():
        m=v['paths']
        rows['N'+k]=(pairs(m['cpu4'],True),pairs(m['resident'],True),pairs(m['host'],True),m['host']['n'])
    a=read(root,att_name)
    for r in a['rows']:
        m=r['modes']
        rows['S'+str(r['sequence'])]=(pairs(m['cpu_bf16']),pairs(m['tt_resident']),pairs(m['tt_host_roundtrip']),m['tt_host_roundtrip']['samples'])
    a=read(root,'policy/policy-latency.json')
    for r in a['rows']:
        rows['P'+r['mode']+str(r['batch'])]=([r['cpu_p50_ms'],r['cpu_p95_ms']],['',''],[r['tt_p50_ms'],r['tt_p95_ms']],r['measured_calls'])
    a=read(root,'update/results.json')['cases']
    rows['U']=(pairs(a['cpu_matched_vector']),pairs(a['xla_resident_vector']),pairs(a['xla_host_roundtrip_vector']),len(a['xla_resident_vector']['latency_ns']))
    a={r['case']:r for r in read(root,'vision/results.json')['cases']}
    for k,prefix,suffix,cpu in [('Vn','ttnn','forward','cpu_forward_native_runtime'),('Vxf','xla','forward','cpu_forward'),('Vxb','xla','forward_backward','cpu_forward_backward')]:
        h=a[prefix+'_host_roundtrip_'+suffix]
        rows[k]=(pairs(a[cpu]),pairs(a[prefix+'_resident_'+suffix]),pairs(h),h['n'])
    return rows
old=cases(O)
new=cases(D)
control=cases(D,'native/control-x1.json','attention/measurements-x1.json')
mapping={'N':(5,5,15,15),'S':(29,21,27,19),'P':(13,13,19,27),'U':(21,29,17,25),'V':(21,29,17,25)}
keys=['Pvector1','U','S64','S2048','Nopenvla_action','Nopenvla_vocab','Vn','Ncdf','Npow','Nprod','Ngelu','Nmm32','Nmm256','Nmm1024','Nmm2048','S256','S1024','Vxf','Vxb','Pdot_primitive1','Pdot_primitive4','Pvector4']
oldcsv=list(csv.DictReader((site/'latency.csv').open(encoding='utf-8-sig')))
assert len(oldcsv)==len(keys)==22
records=[]
for r,key in zip(oldcsv,keys):
    cpu,res,host,n=new[key]
    prev=old[key]
    assert abs(prev[2][0]-float(r['roundtrip_p50_ms']))<1e-10,key
    fresh=key[0] in ('N','S')
    ref=(control if fresh else old)[key]
    s,node,s1,node1=mapping[key[0]]
    records.append(dict(group=r['group'],case=r['case'],input=r['input'],key=key,n=n,cpu_threads=r['cpu_threads'],cpu_p50_ms=cpu[0],cpu_p95_ms=cpu[1],resident_p50_ms=res[0],resident_p95_ms=res[1],roundtrip_p50_ms=host[0],roundtrip_p95_ms=host[1],x8_selector=s,x8_node=node,x1_selector=s1,x1_node=node1,x1_source='이번 대조' if fresh else '이전 측정',x1_n=ref[3],x1_resident_p50_ms=ref[1][0],x1_resident_p95_ms=ref[1][1],x1_roundtrip_p50_ms=ref[2][0],x1_roundtrip_p95_ms=ref[2][1],prior_width=8 if key[0]=='S' else 1,prior_roundtrip_p50_ms=prev[2][0],prior_roundtrip_p95_ms=prev[2][1],scope=r['scope']))
def save(name,rows):
    with (site/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
save('latency-x8.csv',records)
native=read(D,'native/results.json')['results']
cpu=[]
for key in ('mm32','mm256','mm1024','mm2048','openvla_action','openvla_vocab'):
    for t in (1,4,8,16,32):
        v=native[key]['paths']['cpu'+str(t)] if t<=4 else read(D,f'native/cpu-{t}.json')['results'][key]
        med,p95=pairs(v,True)
        cpu.append(dict(case=key,threads=t,n=v['n'],p50_ms=med,p95_ms=p95))
save('x8-cpu-scaling.csv',cpu)
trans=[]
for w in (1,8):
    a,b=[read(D,f'native/copy-x{w}-{i}.json')['rows'] for i in 'ab']
    for x,y in zip(a,b):
        samples=sorted(x['samples_ms']+y['samples_ms']);p50=statistics.median(samples);p95=samples[151]+.05*(samples[152]-samples[151])
        trans.append(dict(width=w,bytes=x['bytes'],direction=x['direction'],n=len(samples),p50_ms=p50,p95_ms=p95,effective_GB_s=x['bytes']/p50/1e6))
save('x8-transfer.csv',trans)
