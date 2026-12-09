"""Fixed-shape tensor friction-patch preparation for the full original scene.

No host branching on contact data, sorting, dynamic indexing or CPU patch work.
Every original shape-pair manager has at most four native manifold slots; the
source's complete 32-patch persistent cache and overflow behavior are retained.
This module is not yet attached to the running contact impulse solver.
"""
import numpy as np
import jax.numpy as jp

from .physx_friction_patches import SAME_NORMAL, END


def dot(a,b): return jp.sum(a*b,axis=-1)


def cross(a,b):
    return jp.stack((a[...,1]*b[...,2]-a[...,2]*b[...,1],
                     a[...,2]*b[...,0]-a[...,0]*b[...,2],
                     a[...,0]*b[...,1]-a[...,1]*b[...,0]),axis=-1)


def rotate(q,v):
    t=2.*cross(q[...,:3],v)
    return v+q[...,3:4]*t+cross(q[...,:3],t)


def conjugate(q): return jp.concatenate((-q[...,:3],q[...,3:4]),axis=-1)


def product(a,b):
    return jp.concatenate((a[...,3:4]*b[...,:3]+b[...,3:4]*a[...,:3]+cross(a[...,:3],b[...,:3]),
                           (a[...,3]*b[...,3]-dot(a[...,:3],b[...,:3]))[...,None]),axis=-1)


def function(slots=4):
    if not 1<=slots<=4: raise ValueError('Original native managers support one to four manifold slots')
    bank_size=32
    bank_index=jp.arange(bank_size,dtype=jp.float32)
    lower=jp.asarray(np.tril(np.ones((bank_size,bank_size),np.float32),-1))
    large=jp.asarray(np.finfo(np.float32).max/np.float32(4),jp.float32)

    def prepare(contacts, contact_valid, poses, previous, previous_valid, settings):
        # settings[B,4]: correlation distance, friction offset, rest distance,
        # pair disableStrongFriction. All validity arrays have float32 ABI.
        av,bv=poses[:,0,:],poses[:,1,:]
        aq,bq=av[:,3:],bv[:,3:]
        relative_q=product(conjugate(aq),bq)
        relative_p=rotate(conjugate(aq),bv[:,:3]-av[:,:3])
        norm_match=dot(previous[:,:,6:9],rotate(relative_q[:,None,:],previous[:,:,9:12]))>SAME_NORMAL
        old_count=previous[:,:,2]
        close=jp.ones_like(norm_match)
        for j in range(2):
            other=relative_p[:,None,:]+rotate(relative_q[:,None,:],previous[:,:,18+3*j:21+3*j])
            separation=jp.abs(dot(previous[:,:,12+3*j:15+3*j]-other,previous[:,:,6:9]))
            close=close&((old_count<=j)|(separation<settings[:,0:1]))
        flag=jp.floor(previous[:,:,1]/2.)-2.*jp.floor(previous[:,:,1]/4.)
        keep=(previous_valid>0)&(previous[:,:,0]==0)&(old_count>0)&(flag==0)&norm_match&close
        any_contact=jp.sum(contact_valid,axis=1)>0
        keep=keep&(settings[:,3:4]==0)&any_contact[:,None]
        # Stable compaction via a fixed 32x32 selection matrix; no gather.
        ranks=jp.matmul(keep.astype(jp.float32),lower.T)
        select=(ranks[:,:,None]==bank_index[None,None,:])&keep[:,:,None]
        bank=jp.einsum('bso,bsv->bov',select.astype(jp.float32),previous)
        n=jp.sum(keep,axis=1)
        reused=n
        valid=bank_index[None,:]<n[:,None]
        world_normal=rotate(aq[:,None,:],bank[:,:,6:9])

        # Consecutive contact patches compare against the run's FIRST normal.
        first=contacts[:,0,:]
        cp_id=jp.zeros_like(contact_valid)
        starts=[];ordinal=jp.zeros_like(n)
        for i in range(slots):
            current=contacts[:,i,:]
            same=jp.all(current[:,7:10]==first[:,7:10],axis=1)&(dot(current[:,3:6],first[:,3:6])>=SAME_NORMAL)
            start=(contact_valid[:,i]>0)&((~same) if i else jp.ones_like(same))
            if i: ordinal=ordinal+start.astype(jp.float32)
            first=jp.where(start[:,None],current,first)
            cp_id=cp_id+jp.asarray(np.eye(slots,dtype=np.float32)[i])[None,:]*ordinal[:,None]
            starts.append(start)
        cp_count=jp.sum(jp.stack(starts,axis=1).astype(jp.float32),axis=1)
        membership=jp.full_like(contact_valid,-1.)
        heads=jp.full_like(valid,END,dtype=jp.float32)
        overflow=jp.zeros_like(n,dtype=jp.bool_)
        for i in range(slots):
            c=contacts[:,i,:]; start=starts[i]
            match=valid&(dot(world_normal,c[:,3:6][:,None,:])>=SAME_NORMAL)&jp.all(bank[:,:,3:6]==c[:,7:10][:,None,:],axis=2)
            first_match=jp.min(jp.where(match,bank_index[None,:],32.),axis=1)
            new=start&(first_match==32.)
            accepted=start&((~new)|(n<32.))
            overflow=overflow|(new&(n==32.))
            chosen=jp.where(new,n,first_match)
            append=new&(n<32.)
            update=(bank_index[None,:]==chosen[:,None])&append[:,None]
            value=jp.concatenate((jp.zeros_like(c[:,0:1]),c[:,10:11],jp.zeros_like(c[:,0:1]),c[:,7:10],
                rotate(conjugate(aq),c[:,3:6]),rotate(conjugate(bq),c[:,3:6]),
                jp.zeros((contacts.shape[0],12),jp.float32),relative_q),axis=1)
            bank=jp.where(update[:,:,None],value[:,None,:],bank)
            world_normal=jp.where(update[:,:,None],c[:,3:6][:,None,:],world_normal)
            valid=valid|update
            heads=jp.where((bank_index[None,:]==chosen[:,None])&accepted[:,None],cp_id[:,i:i+1],heads)
            assignment=(cp_id==cp_id[:,i:i+1])&(contact_valid>0)&accepted[:,None]
            membership=jp.where(assignment,chosen[:,None],membership)
            n=n+append.astype(jp.float32)

        member=(membership[:,None,:]==bank_index[None,:,None])&(contact_valid[:,None,:]>0)
        counts=jp.sum(member.astype(jp.float32),axis=2)
        points=contacts[:,:,:3][:,None,:,:]
        lo=jp.min(jp.where(member[:,:,:,None],points,large),axis=2)
        hi=jp.max(jp.where(member[:,:,:,None],points,-large),axis=2)
        active=valid&(counts>0)
        local0,local1=bank[:,:,12:15],bank[:,:,15:18]
        rebuild=(bank[:,:,2]==2)&active&(4.*dot(local0-local1,local0-local1)<dot(hi-lo,hi-lo))
        initial=jp.where(rebuild,0.,bank[:,:,2])
        count=initial
        a0=av[:,:3][:,None,:]+rotate(aq[:,None,:],local0)
        a1=av[:,:3][:,None,:]+rotate(aq[:,None,:],local1)
        ids0=jp.full_like(count,END);ids1=jp.full_like(count,END)
        distance=jp.zeros_like(count)
        grow=active&(initial<2)
        # Linked lists prepend runs, and traverse each run's contacts forward.
        for run in reversed(range(slots)):
            for j in range(slots):
                point=contacts[:,j:j+1,:3]
                eligible=grow&member[:,:,j]&(cp_id[:,j:j+1]==run)&(contacts[:,j:j+1,6]<(settings[:,1:2]+settings[:,2:3]))
                zero=eligible&(count==0);one=eligible&(count==1);two=eligible&(count==2)
                d0=dot(point-a0,point-a0);d1=dot(point-a1,point-a1)
                second=one&(d0>1e-8)
                move1=two&(d0>d1)&(d0>distance)
                move0=two&(d0<=d1)&(d1>distance)
                a0=jp.where((zero|move0)[:,:,None],point,a0)
                a1=jp.where((second|move1)[:,:,None],point,a1)
                ids0=jp.where(zero|move0,float(j),ids0)
                ids1=jp.where(second|move1,float(j),ids1)
                distance=jp.where(one|move1,d0,jp.where(move0,d1,distance))
                count=count+zero.astype(jp.float32)+second.astype(jp.float32)
        local_a=[];local_b=[]
        for j,anchor in enumerate((a0,a1)):
            update=grow&(initial<=j)&(count>j)
            va=rotate(conjugate(aq[:,None,:]),anchor-av[:,:3][:,None,:])
            vb=rotate(conjugate(bq[:,None,:]),anchor-bv[:,:3][:,None,:])
            va=jp.where(update[:,:,None],va,bank[:,:,12+j*3:15+j*3])
            vb=jp.where(update[:,:,None],vb,bank[:,:,18+j*3:21+j*3])
            local_a.append(jp.where((count>j)[:,:,None],va,0.))
            local_b.append(jp.where((count>j)[:,:,None],vb,0.))
        values=jp.concatenate((bank[:,:,:2],count[:,:,None],bank[:,:,3:12],*local_a,*local_b,bank[:,:,24:]),axis=2)
        packed=jp.concatenate((values,world_normal,counts[:,:,None],ids0[:,:,None],ids1[:,:,None],lo,hi,heads[:,:,None]),axis=2)
        packed=jp.where(valid[:,:,None],packed,0.)
        meta=jp.stack((n,cp_count,overflow.astype(jp.float32),reused),axis=1)
        cookie_values=jp.where(valid[:,:,None],values,0.)
        return packed,valid.astype(jp.float32),active.astype(jp.float32),membership,meta,cookie_values
    return prepare
