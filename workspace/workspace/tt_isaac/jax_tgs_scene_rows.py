"""Device tensor links from full-body inertia/kinematics to original TGS rows."""
import numpy as np
import jax.numpy as jp

from . import jax_tgs_rows as rows


def gather_body(values,body_ids):
    # Fixed dimensions and a tensor selector avoid unsupported dynamic gathers.
    selector=(body_ids[:,:,None]==jp.arange(values.shape[0],dtype=jp.float32)[None,None,:]).astype(jp.float32)
    result=jp.einsum('nkb,bj->nkj',selector,jp.reshape(values,(values.shape[0],-1)))
    return jp.reshape(result,(*body_ids.shape,*values.shape[1:]))


def body_response(jacobian,inverse_mass,articulation_mask,cfm_scale,qvel):
    response,cfm=rows.body_response(jacobian,inverse_mass,articulation_mask,cfm_scale)
    return response,cfm,jp.einsum('bin,n->bi',jacobian,qvel)


def normal_function(model,pairs):
    body_ids=jp.asarray(np.asarray(model.geom_bodyid[pairs][:,::-1],np.float32))
    def prepare(contact,com,velocity,response,cfm,settings):
        pair_com=gather_body(com,body_ids);pair_velocity=gather_body(velocity,body_ids)
        pair_response=gather_body(response,body_ids);pair_cfm=jp.max(gather_body(cfm[:,None],body_ids)[:,:,0],axis=1)
        settings=jp.concatenate((settings[:,:4],pair_cfm[:,None],settings[:,5:]),axis=1)
        return rows.normal_prepare(contact,pair_com,pair_velocity,pair_response,settings),pair_velocity
    return prepare


def friction_prepare(normal,com,lever,velocity,response,cfm,body_ids,target_velocity,settings):
    pair_com=gather_body(com,body_ids);pair_velocity=gather_body(velocity,body_ids)
    pair_response=gather_body(response,body_ids);pair_cfm=jp.max(gather_body(cfm[:,None],body_ids)[:,:,0],axis=1)
    settings=jp.concatenate((settings[:,:3],pair_cfm[:,None],settings[:,4:]),axis=1)
    return rows.friction_prepare(normal,pair_com,lever,pair_velocity,pair_response,target_velocity,settings),pair_velocity
