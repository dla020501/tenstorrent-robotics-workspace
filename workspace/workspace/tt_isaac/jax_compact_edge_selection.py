"""Select the winning Cartesian edge from the original compact edge arrays.

The SAT axis/edge tests and winning index remain unchanged. Avoid a generated
large dynamic gather that returned the wrong A edge despite the correct index.
"""
import ast
import copy


def install():
    from unittest.mock import patch
    from mujoco.mjx._src import collision_convex as convex
    from .jax_mjx_compat import install_edge_pair_expansion
    install_edge_pair_expansion()
    previous=convex._sat_gaussmap
    if getattr(previous,'_tt_compact_edge_selection',False):return
    captured=[];increment=ast.increment_lineno
    def capture(tree,offset):
        captured.append(copy.deepcopy(tree));return increment(tree,offset)
    try:
        convex._sat_gaussmap=previous._tt_original
        with patch.object(ast,'increment_lineno',capture):install_edge_pair_expansion()
    finally:convex._sat_gaussmap=previous
    if len(captured)!=1:raise RuntimeError('Native SAT expansion source was not captured')
    tree=captured[0];body=[];changed=0
    replacement=ast.parse('''
edge_index_float = best_edge_idx.astype(jp.float32)
compact_b_index = jp.floor(edge_index_float / float(edges_a.shape[0]))
compact_a_index = edge_index_float - compact_b_index * float(edges_a.shape[0])
compact_a_mask = (jp.arange(edges_a.shape[0], dtype=jp.float32) == compact_a_index).astype(jp.float32)
compact_b_mask = (jp.arange(edges_b.shape[0], dtype=jp.float32) == compact_b_index).astype(jp.float32)
a_closest, b_closest = math.closest_segment_to_segment_points(
    compact_a_mask @ edges_a[:, 0], compact_a_mask @ edges_a[:, 1],
    compact_b_mask @ edges_b[:, 0], compact_b_mask @ edges_b[:, 1])
''').body
    for node in tree.body[0].body:
        if (isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Tuple)
                and [getattr(x,'id',None) for x in node.targets[0].elts]==['a_closest','b_closest']):
            body.extend(replacement);changed+=1
        else:body.append(node)
    if changed!=1:raise RuntimeError('Native SAT closest-point source changed')
    tree.body[0].body=body;ast.fix_missing_locations(tree)
    namespace=dict(convex.__dict__);exec(compile(tree,'<compact-edge-selection>','exec'),namespace)
    function=namespace['_sat_gaussmap'];function._tt_edge_expansion=True
    function._tt_original=previous._tt_original;function._tt_compact_edge_selection=True
    function._tt_source_tree=copy.deepcopy(tree);convex._sat_gaussmap=function
