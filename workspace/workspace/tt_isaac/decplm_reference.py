"""Reference-fixture helpers; never called as a simulation physics fallback."""


def complete_contact_metadata(model,state):
    """Give unused reference slots actual scene material/filter metadata.

    mjx.put_data pads absent C contacts with zero friction, which is not valid
    input to make_constraint (0/0 tangent impedance). Actual MJX collision slots
    always retain real scene materials, including for separated geometry.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from mujoco.mjx._src import collision_driver as driver
    groups=driver._contact_groups(model,state)
    ordered=[]
    for condim in sorted({key.condim for key in groups}):
        for key,contact in groups.items():
            if key.condim!=condim:continue
            repeat=driver._COLLISION_FUNC[key.types].ncon
            if repeat>1:contact=jax.tree_util.tree_map(lambda x:jnp.repeat(x,repeat,axis=0),contact)
            ordered.append(contact)
    contact=jax.tree_util.tree_map(lambda *x:jnp.concatenate(x),*ordered)
    count=int(np.sum(np.asarray(state.contact.dist)<1e9))
    # This fixture has four floor/payload contacts, the first collision group.
    # Fail if its ordering changes, rather than attach forces to the wrong pair.
    np.testing.assert_array_equal(contact.geom[:count],state.contact.geom[:count])
    values={}
    for name in ('includemargin','friction','solref','solreffriction','solimp'):
        original=getattr(state.contact,name);candidate=getattr(contact,name)
        values[name]=jnp.concatenate((original[:count],candidate[count:]))
    values.update(dist=jnp.concatenate((state.contact.dist[:count],jnp.ones(state.ncon-count))),
                  pos=state.contact.pos,frame=state.contact.frame)
    return state.replace(contact=contact.replace(**values))
