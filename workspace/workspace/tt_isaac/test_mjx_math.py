"""CPU reference regressions for the physics compiler's array decompositions.

Run with JAX_PLATFORMS=cpu .venv-mjx/bin/python -m unittest tt_isaac.test_mjx_math.
Native device programs are independently checked by decplm_pipeline/collision.
"""
import os
os.environ['JAX_PLATFORMS']='cpu'

import unittest
try:
    import jax.numpy as jnp
    from jax import lax
except ModuleNotFoundError as error:
    raise unittest.SkipTest('Run lowering references in .venv-mjx') from error
import numpy as np

from .jax_linalg import argreduce,boolean_reduce,cholesky,dot_general,dynamic_point_slice,gather_points,gather_windows,reduce_sum,scatter_batched_points,triangular_solve


class PhysicsLoweringReferences(unittest.TestCase):
    def test_edge_pair_expansion_matches_original_convex_collision(self):
        import types
        import jax
        from mujoco.mjx._src import collision_convex as cc,mesh
        from mujoco.mjx._src.collision_types import GeomInfo
        from .jax_mjx_compat import install_edge_pair_expansion
        original=cc._sat_gaussmap
        def caller(sat):
            namespace={**cc._convex_convex.__globals__,'_sat_gaussmap':sat}
            return jax.jit(types.FunctionType(cc._convex_convex.__code__,namespace))
        def box(position,rotation,size):
            value=mesh.box(GeomInfo(position[None],rotation[None],size[None]))
            return value.replace(pos=value.pos[0],mat=value.mat[0],size=value.size[0],vert=value.vert[0],face=value.face[0])
        before=caller(original)
        try:
            install_edge_pair_expansion();after=caller(cc._sat_gaussmap)
            first=box(jnp.zeros(3),jnp.eye(3),jnp.asarray([.2,.3,.4]))
            for x,angle in ((1.,0.),(.35,.2),(.1,-.31)):
                c,s=np.cos(angle),np.sin(angle)
                rotation=jnp.asarray([[c,-s,0],[s,c,0],[0,0,1]],dtype=jnp.float32)
                second=box(jnp.asarray([x,.02,.01]),rotation,jnp.asarray([.2,.3,.4]))
                for actual,expected in zip(after(first,second),before(first,second)):
                    np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)
        finally:cc._sat_gaussmap=original

    def test_batched_vector_dot_preserves_all_batch_coordinates(self):
        a=jnp.arange(2*7*3,dtype=jnp.float32).reshape(2,7,3)
        b=(a%5)-2
        dimensions=(((2,),(2,)),((0,1),(0,1)))
        np.testing.assert_array_equal(dot_general(a,b,dimensions),lax.dot_general(a,b,dimensions))

    def test_short_matrix_vector_contractions_keep_free_axis_order(self):
        a=jnp.arange(3*7*3,dtype=jnp.float32).reshape(3,7,3)
        b=(jnp.arange(7*3,dtype=jnp.float32).reshape(7,3)%5)-2
        for left,right,dimensions in ((a,b,(((2,),(1,)),((1,),(0,)))),
                                      (b,a,(((1,),(2,)),((0,),(1,))))):
            np.testing.assert_array_equal(dot_general(left,right,dimensions),lax.dot_general(left,right,dimensions))

    def test_large_matrix_vector_contractions_preserve_batch_and_free_axes(self):
        rng=np.random.default_rng(83)
        matrix=jnp.asarray(rng.integers(-3,4,size=(2,7,54)).astype('float32'))
        vector=jnp.asarray(rng.integers(-3,4,size=(2,54)).astype('float32'))
        for left,right,dimensions in ((matrix,vector,(((2,),(1,)),((0,),(0,)))),
                                      (vector,matrix,(((1,),(2,)),((0,),(0,))))):
            np.testing.assert_array_equal(dot_general(left,right,dimensions),lax.dot_general(left,right,dimensions))
    def test_multiaxis_contact_reduction_preserves_free_coordinates(self):
        rng=np.random.default_rng(31)
        for shape,axes in (((7,180,12),(2,)),((3,5,7,12),(1,3)),((12,),(0,)),((4,3,9),(0,1,2))):
            value=jnp.asarray(rng.integers(-3,4,size=shape).astype('float32'))
            np.testing.assert_array_equal(reduce_sum(value,axes),jnp.sum(value,axis=axes))

    def test_first_index_extrema_nan_and_ties(self):
        rng=np.random.default_rng(4)
        for n in (1,3,6,9,13):
            for axis in (0,1):
                for maximum in (False,True):
                    a=rng.integers(-2,3,size=(n,7)).astype('float32')
                    a[0,0]=np.nan;a[-1,-1]=np.inf
                    expected=(jnp.argmax if maximum else jnp.argmin)(a,axis=axis)
                    np.testing.assert_array_equal(argreduce(jnp.asarray(a),axis,jnp.int32,maximum),expected)

    def test_unselected_infinities_do_not_poison_gather(self):
        a=jnp.asarray([[-jnp.inf,jnp.inf],[1.,2.],[jnp.nan,4.]])
        index=jnp.asarray([[1],[0],[2]])
        dims=lax.GatherDimensionNumbers(offset_dims=(1,),collapsed_slice_dims=(0,),start_index_map=(0,))
        expected=lax.gather(a,index,dims,(1,2))
        actual=gather_points(a,index,dims,lax.GatherScatterMode.PROMISE_IN_BOUNDS,None)
        np.testing.assert_array_equal(np.asarray(actual),np.asarray(expected))

    def test_gather_preserves_boolean_dtype(self):
        a=jnp.array([[False,True],[True,False]]);index=jnp.array([[1],[0]])
        dims=lax.GatherDimensionNumbers(offset_dims=(1,),collapsed_slice_dims=(0,),start_index_map=(0,))
        actual=gather_points(a,index,dims,lax.GatherScatterMode.PROMISE_IN_BOUNDS,None)
        self.assertEqual(actual.dtype,jnp.bool_)
        np.testing.assert_array_equal(actual,a[::-1])

    def test_convex_edge_gather_keeps_matrix_windows_and_batch_order(self):
        a=jnp.arange(3*7*2*3,dtype=jnp.float32).reshape(3,7,2,3)
        index=(jnp.arange(11*3).reshape(11,3,1)%7).astype(jnp.int32)
        dims=lax.GatherDimensionNumbers(offset_dims=(2,3),collapsed_slice_dims=(1,),
            start_index_map=(1,),operand_batching_dims=(0,),start_indices_batching_dims=(1,))
        expected=lax.gather(a,index,dims,(1,1,2,3))
        actual=gather_points(a,index,dims,lax.GatherScatterMode.PROMISE_IN_BOUNDS,None)
        np.testing.assert_array_equal(actual,expected)

    def test_full_axis_and_retained_unit_windows(self):
        for batching in (False,True):
            a=jnp.arange(3*7*4,dtype=jnp.float32).reshape(3,7,4) if batching else jnp.arange(7*4,dtype=jnp.float32).reshape(7,4)
            index=jnp.array([[2,0],[3,0],[6,0]])
            dims=lax.GatherDimensionNumbers(offset_dims=(1,2),collapsed_slice_dims=(),
                start_index_map=(1,2) if batching else (0,1),operand_batching_dims=(0,) if batching else (),
                start_indices_batching_dims=(0,) if batching else ())
            sizes=(1,1,4) if batching else (1,4)
            actual=gather_windows(a,index,dims,sizes,lax.GatherScatterMode.PROMISE_IN_BOUNDS,None)
            np.testing.assert_array_equal(actual,lax.gather(a,index,dims,sizes))

    def test_any_all_are_normalized_predicates(self):
        a=jnp.asarray([[True,True,True],[True,False,False],[False,False,False]])
        for all_values in (False,True):
            actual=boolean_reduce(a,(1,),all_values)
            expected=(jnp.all if all_values else jnp.any)(a,axis=1)
            np.testing.assert_array_equal(actual,expected)
            np.testing.assert_array_equal(actual.astype(jnp.float32),np.asarray(expected,dtype='float32'))

    def test_dynamic_selection_clamps_and_keeps_full_matrix_windows(self):
        a=jnp.arange(4*7*2*3,dtype=jnp.float32).reshape(4,7,2,3)
        a=a.at[0,0,0,0].set(jnp.inf)
        for starts in ((2,3,0,0),(-5,20,0,0),(0,0,0,0)):
            for sizes in ((1,1,2,3),(4,1,2,3),(4,7,2,3)):
                expected=lax.dynamic_slice_p.bind(a,*[jnp.asarray(i) for i in starts],slice_sizes=sizes)
                actual=dynamic_point_slice(a,tuple(jnp.asarray(i) for i in starts),sizes)
                np.testing.assert_array_equal(actual,expected)

    def test_spd54_force_balance(self):
        rng=np.random.default_rng(9)
        q,_=np.linalg.qr(rng.normal(size=(54,54)))
        a=(q@np.diag(np.geomspace(1,100,54))@q.T).astype('float32')
        b=rng.normal(size=(54,1)).astype('float32')
        l=cholesky(jnp.asarray(a))
        y=triangular_solve(l,jnp.asarray(b),left_side=True,lower=True,transpose_a=False,conjugate_a=False,unit_diagonal=False)
        x=triangular_solve(l,y,left_side=True,lower=True,transpose_a=True,conjugate_a=False,unit_diagonal=False)
        self.assertLess(np.linalg.norm(a@np.asarray(x)-b)/np.linalg.norm(b),2e-5)

    def test_batched_constraint_updates(self):
        for width in (1,6):
            a=jnp.zeros((3,5,width));index=jnp.array([[[1],[1]],[[2],[4]],[[0],[3]]])
            updates=jnp.arange(6*width,dtype='float32').reshape(3,2,width)
            dims=lax.ScatterDimensionNumbers(update_window_dims=(2,),inserted_window_dims=(1,),
                scatter_dims_to_operand_dims=(1,),operand_batching_dims=(0,),scatter_indices_batching_dims=(0,))
            for replace in (False,True):
                operation=lax.scatter if replace else lax.scatter_add
                actual=scatter_batched_points(a,index,updates,dims,lax.GatherScatterMode.PROMISE_IN_BOUNDS,replace)
                np.testing.assert_array_equal(actual,operation(a,index,updates,dims))


if __name__=='__main__':unittest.main()
