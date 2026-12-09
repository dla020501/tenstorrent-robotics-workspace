"""Prepare the full3-contact plane/mesh NoC geometry kernel, CPU-only build."""
from pathlib import Path
import shlex
import subprocess
from .storage import ROOT,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_cplanemesh_reference import directory,sources
from .mujoco_nativeccd_noc_reference import directory as base_directory
from .mujoco_nativeccd_noc_device import checked as checked_base,COMPILER


def prepare():
    base=checked_base();folder=directory();r=read_json(folder/'reference.json',{});a=read_json(folder/'audit.json',{})
    if (folder/'device-contract.json').exists():raise FileExistsError('Preserve plane/mesh NoC compile')
    if not r.get('passed') or len(r.get('cases',[]))!=3640 or r.get('sources_sha256')!=sources() \
            or not a.get('passed') or a.get('reference_sha256')!=digest(folder/'reference.json') \
            or a.get('auditor_sha256')!=digest(ROOT/'tt_isaac/mujoco_cplanemesh_audit.py') \
            or not closed({str(folder/n):sha for n,sha in r.get('outputs_sha256',{}).items()}):raise ValueError('Complete current original C and packet replay proof required')
    original=ROOT/'tt_isaac/kernels/mujoco_nativeccd_noc_geometry_reader.cpp'
    text=original.read_text()
    replacements={
        '#include "mujoco_nativeccd_noc_api.cpp"':'#include "mujoco_cplanemesh_api.cpp"',
        'base+196736':'base+196928',
        'packed+8176':'packed+8174',
        'input[30]=constants[6];input[31]=constants[7];':'input[30]=constants[6];input[31]=constants[7];input[32]=constants[8];',
        'int n=nativeccd_contacts(':'int n=cplanemesh_contacts(',
        '''if(n==1) {
      dist[0]=float(contact[0]);
      for(unsigned j=0;j<3;j++)pos[j]=float(contact[1+j]);
      for(unsigned j=0;j<9;j++)frame[j]=float(contact[4+j]);
    }''':'''if(n>0 && n<=3) for(int k=0;k<n;k++) {
      dist[k]=float(contact[13*k]);
      for(unsigned j=0;j<3;j++)pos[3*k+j]=float(contact[13*k+1+j]);
      for(unsigned j=0;j<9;j++)frame[9*k+j]=float(contact[13*k+4+j]);
    }'''}
    for before,after in replacements.items():
        if text.count(before)!=1:raise ValueError('Sealed NoC geometry entry changed: '+before)
        text=text.replace(before,after,1)
    target=ROOT/'tt_isaac/kernels/mujoco_cplanemesh_geometry_reader.cpp';target.write_text(text)
    cmd=base['kernels']['geometry']['command'].copy()
    cmd[cmd.index('-c')+1]=str(target);cmd[cmd.index('-o')+1]=str(folder/'geometry-bh.o');cmd[cmd.index('-MF')+1]=str(folder/'geometry-bh.d')
    result=subprocess.run(cmd,capture_output=True,text=True);(folder/'compile.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Plane/mesh NoC geometry cross compile failed')
    frames=[]
    for line in (folder/'geometry-bh.su').read_text().splitlines():
        function,amount,kind=line.split('\t');frames.append(dict(function=function,bytes=int(amount),kind=kind))
    total=sum(row['bytes'] for row in frames)
    if not 0<total<=6144 or any(row['kind']!='static' for row in frames):raise ValueError('Plane/mesh NoC stack budget exceeded')
    deps=shlex.split((folder/'geometry-bh.d').read_text().replace('\\\n',' ').split(':',1)[1])
    files=[Path(__file__),ROOT/'tt_isaac/mujoco_cplanemesh_audit.py',original,target,ROOT/'tt_isaac/kernels/mujoco_nativeccd_noc_transport.hpp',base_directory()/'device-contract.json']
    c=dict(passed=True,state='prepared',sources_sha256={**sources(),**{str(p):digest(p) for p in files}},
        reference_sha256=digest(folder/'reference.json'),audit_sha256=digest(folder/'audit.json'),compiler_sha256=digest(COMPILER),
        header_dependencies_sha256={p:digest(p) for p in deps},command=cmd,frames=frames,all_emitted_frame_sum_bytes=total,
        outputs_sha256={n:digest(folder/n) for n in ('geometry-bh.o','geometry-bh.d','geometry-bh.su','compile.log')},
        transformation=dict(base_sha256=digest(original),output_sha256=digest(target),contact_buffer_bytes=312,contact_buffer_offset=196608,stats_offset=196928,constants_word=8174),
        native_verified=False,connected_physics_verified=False,task_success=False,
        scope='Actual NoC geometry source/Metal-header RISC object build, full3-contact output with separate scratch; hardware JIT/execution and full solver integration pending',checked_at=now())
    write_json(folder/'device-contract.json',c);print('PLANE_MESH_NOC_PREPARED',total,flush=True);return c


if __name__=='__main__':prepare()
