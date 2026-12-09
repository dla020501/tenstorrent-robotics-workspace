"""Meaningful manifold invariants: repeated constraints vs physical contacts."""
import os
os.environ['JAX_PLATFORMS']='cpu'
import unittest
import numpy as np
import jax
import jax.numpy as jp
from .jax_manifold import unique_contacts


class ManifoldCleanup(unittest.TestCase):
    def test_repeated_clipped_endpoint_survives_native_cpu_roundoff(self):
        # Actual failed task: repeated endpoints differed by1.5e-8m on CPU,
        # but were bit-identical on NPU. Both must yield the same two contacts.
        position=jp.asarray([[.30358842,-.02249154,.36452824],
                             [.304218,-.01629213,.33224565],
                             [.304218,-.01629212,.33224565],
                             [.30358842,-.02249154,.36452824]])
        distance=jp.asarray([-.01794204,-.00154619,-.001546185,-.01794204])
        frame=jp.tile(jp.eye(3),(4,1,1)).at[2,0,0].add(1e-7)
        result=unique_contacts(distance,position,frame)
        np.testing.assert_array_equal(np.asarray(result[0])<0,[True,True,False,False])

    def test_micrometer_separated_points_are_not_merged(self):
        position=jp.zeros((4,3)).at[1,0].set(5e-6)
        distance=jp.asarray([-.002,-.002,-.002005,-.002])
        frame=jp.tile(jp.eye(3),(4,1,1)).at[3,1,1].set(.99999)
        np.testing.assert_array_equal(unique_contacts(distance,position,frame)[0],distance)

    def test_repeated_vertex_does_not_create_four_constraints(self):
        distance=jp.full(8,-.002);position=jp.ones((8,3));frame=jp.tile(jp.eye(3),(8,1,1))
        actual=jax.jit(unique_contacts)(distance,position,frame)
        np.testing.assert_array_equal(actual[0],np.array([-.002,1,1,1,-.002,1,1,1],dtype='float32'))
        np.testing.assert_array_equal(actual[1],position);np.testing.assert_array_equal(actual[2],frame)

    def test_distinct_position_depth_or_friction_frame_survives(self):
        distance=jp.asarray([-.002,-.002,-.003,-.002]);position=jp.zeros((4,3)).at[1,0].set(.001)
        frame=jp.tile(jp.eye(3),(4,1,1)).at[3,1,1].set(-1.)
        actual=unique_contacts(distance,position,frame)
        np.testing.assert_array_equal(actual[0],distance)

    def test_separated_slots_remain_inactive(self):
        actual=unique_contacts(jp.ones(4),jp.zeros((4,3)),jp.tile(jp.eye(3),(4,1,1)))
        np.testing.assert_array_equal(actual[0],np.ones(4))

    def test_triangle_contact_set_is_independent_of_repeated_corner_choice(self):
        # Native/CPU argmax can select different repeated fourth vertices on
        # a triangular face. The same three physical contacts must survive.
        triangle=jp.asarray([[0.,0.,0.],[.001,0.,0.],[0.,.001,0.]])
        kept=[]
        for repeated in (0,1,2):
            position=jp.concatenate((triangle,triangle[repeated:repeated+1]))
            distance=jp.asarray([-.003,-.004,-.005,float([-.003,-.004,-.005][repeated])])
            actual=unique_contacts(distance,position,jp.tile(jp.eye(3),(4,1,1)))
            mask=np.asarray(actual[0])<0
            self.assertEqual(int(mask.sum()),3)
            kept.append((np.asarray(actual[0])[mask],np.asarray(actual[1])[mask]))
        for dist,pos in kept:
            np.testing.assert_array_equal(dist,np.asarray([-.003,-.004,-.005],dtype='float32'))
            np.testing.assert_array_equal(pos,triangle)


if __name__=='__main__':unittest.main()
