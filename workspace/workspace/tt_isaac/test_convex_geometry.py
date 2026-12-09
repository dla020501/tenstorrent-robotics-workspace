"""Hull invariants independent of the device compiler and task trajectory."""
import os
os.environ['JAX_PLATFORMS']='cpu'
import unittest
import numpy as np
import mujoco
from mujoco import mjx
from .convex_geometry import rebuild_convex_geometry,POLICY


class ConvexGeometryReferences(unittest.TestCase):
    def test_rebuilt_support_planes_bound_unchanged_vertices(self):
        model=mjx.put_model(mujoco.MjModel.from_xml_string('''<mujoco>
          <asset><mesh name="cube" vertex="-1 -1 -1  1 -1 -1  -1 1 -1  1 1 -1
             -1 -1 1  1 -1 1  -1 1 1  1 1 1"/></asset>
          <worldbody><geom type="plane" size="10 10 .1"/>
            <body pos="0 0 2"><freejoint/><geom type="mesh" mesh="cube"/></body>
          </worldbody></mujoco>'''))
        original=np.asarray(model.mesh_convex[0].vert).copy()
        convex=model.mesh_convex[0]
        # A wrong plane orientation is an explicit invalid topology, while
        # retaining the actual vertices and all original rigid-body fields.
        broken=convex.replace(face_normal=convex.face_normal.at[0].multiply(-1))
        model=model.replace(mesh_convex=[broken])
        repaired,audit=rebuild_convex_geometry(model)
        self.assertEqual(audit['policy'],POLICY)
        self.assertGreater(audit['meshes'][0]['previous_support_plane_violation_m'],1.)
        self.assertLessEqual(audit['meshes'][0]['support_plane_violation_m'],1e-6)
        convex=repaired.mesh_convex[0]
        np.testing.assert_array_equal(convex.vert,original)
        np.testing.assert_array_equal(repaired.body_mass,model.body_mass)
        np.testing.assert_array_equal(repaired.geom_pos,model.geom_pos)
        face=np.asarray(convex.face);normal=np.asarray(convex.face_normal)
        cross=np.cross(face[:,1]-face[:,0],face[:,2]-face[:,0])
        self.assertTrue(np.all(np.sum(cross*normal,axis=1)>0))
        offsets=np.sum(face[:,0]*normal,axis=1)
        self.assertTrue(np.all(original@normal.T-offsets<=1e-6))
        self.assertTrue(np.isfinite(np.asarray(convex.edge_face_normal)).all())
        # Rebuilding an already valid hull must preserve its vertex set.
        again,_=rebuild_convex_geometry(repaired)
        np.testing.assert_array_equal(again.mesh_convex[0].vert,original)


if __name__=='__main__':unittest.main()
