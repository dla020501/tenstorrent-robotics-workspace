"""Complete C box manifold storage, preserving all other original scene slots.

Model metadata construction only. Dynamic collision results come from the
device kernel; no CPU collision/solver callback is used by this layout.
"""
import copy

import numpy as np

CAPACITY = 50


def expanded_layout(schema, capacity=CAPACITY):
    if capacity != CAPACITY:
        raise ValueError('Preserve the full pinned C detector capacity of50')
    group = next(g for g in schema['groups'] if g['id'] == 'g14')
    if group['types'] != [6, 6] or group['slots_per_pair'] != 4:
        raise ValueError('Unexpected original box group')
    old_count = schema['shapes'][str(schema['names']['contact.dist'])][0]
    begin, end, pairs = group['contact_start'], group['contact_stop'], group['pair_count']
    if end - begin != pairs * 4:
        raise ValueError('Inconsistent box pair storage')
    # Repeat each pair's material/body metadata. First four dynamic slots retain
    # their original addresses within the pair; new slots start inactive.
    box_indices = begin + np.arange(pairs)[:, None] * 4 + np.minimum(np.arange(capacity), 3)
    indices = np.r_[np.arange(begin), box_indices.ravel(), np.arange(end, old_count)].astype('int32')
    new_box = np.arange(begin, begin + pairs * capacity).reshape(pairs, capacity)
    extra = new_box[:, 4:].ravel()
    shift = len(indices) - old_count
    result = copy.deepcopy(schema)
    for g in result['groups']:
        if g['id'] == 'g14':
            g.update(contact_stop=begin + pairs * capacity, slots_per_pair=capacity)
        elif g['contact_start'] >= end:
            g['contact_start'] += shift
            g['contact_stop'] += shift
    # Map all old force/contact addresses; no observation consumer may infer
    # them using the old four-slot schema once this layout is selected.
    old_to_new = np.r_[np.arange(begin), new_box[:, :4].ravel(), np.arange(end, old_count) + shift].astype('int32')
    force_count = schema['shapes'][str(schema['names']['efc_force'])][0]
    limit_rows = force_count - old_count * 3
    if limit_rows != 36:
        raise ValueError('Preserve all36 original joint-limit rows')
    rows = np.r_[np.arange(limit_rows), limit_rows + (indices[:, None] * 3 + np.arange(3)).ravel()].astype('int32')
    for name, leaf in result['names'].items():
        shape = result['shapes'][str(leaf)]
        if name.startswith('contact.') and shape:
            shape[0] = len(indices)
        elif name.startswith('efc_') and shape and shape[0] == force_count:
            shape[0] = limit_rows + len(indices) * 3
    return result, indices, rows, extra, old_to_new


def expand_state(state, schema):
    """Expand an MJX reference/template without deleting any old contact row."""
    import jax
    import jax.numpy as jp

    expanded, indices, rows, extra, old_to_new = expanded_layout(schema)
    contact = jax.tree_util.tree_map(lambda x: x[indices], state.contact)
    contact = contact.replace(dim=state.contact.dim[indices],
        efc_address=np.arange(len(indices), dtype='int32') * 3 + state.nl,
        dist=contact.dist.at[extra].set(1.), pos=contact.pos.at[extra].set(0.),
        frame=contact.frame.at[extra].set(jp.eye(3)))
    extra_rows = state.nl + (extra[:, None] * 3 + np.arange(3)).ravel()
    fields = {}
    for name in ('efc_type', 'efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref', 'efc_force'):
        value = getattr(state, name)[rows]
        if name not in ('efc_type',):
            if isinstance(value, np.ndarray):
                value = value.copy()
                value[extra_rows] = 0
            else:
                value = value.at[extra_rows].set(0)
        fields[name] = value
    return state.replace(ncon=len(indices), nefc=len(rows), contact=contact, **fields), expanded, old_to_new
