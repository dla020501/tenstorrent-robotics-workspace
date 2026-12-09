"""Static convex-hull topology from unchanged original collision vertices."""
import hashlib
import numpy as np

POLICY='full-vertex-convex-hull-v1'


def rebuild_convex_geometry(model):
    """Return model collision topology with certified outward support planes.

    MJX's coplanar-facet preprocessing produced non-supporting planes on the
    actual Link2/Link4 CAD meshes. Rebuild closed hull triangles from the same
    vertices; no vertex positions, rigid-body parameters or filters change.
    This is model initialization, never runtime host physics.
    """
    import jax.numpy as jp
    from scipy.spatial import ConvexHull
    from mujoco.mjx._src import mesh
    result=list(model.mesh_convex);audit=[]
    for identifier,convex in enumerate(result):
        if convex is None:continue
        vertices=np.asarray(convex.vert);points=vertices.astype('float64')
        hull=ConvexHull(points);faces=hull.simplices.copy();normals=hull.equations[:,:3]
        cross=np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])
        flip=np.sum(cross*normals,axis=1)<0
        faces[flip]=faces[flip][:,[0,2,1]]
        edges,adjacent=mesh._get_edge_normals(faces,normals)
        new_normals=normals.astype('float32')
        offsets=np.sum(vertices[faces[:,0]]*new_normals,axis=1)
        violation=float(np.max(vertices@new_normals.T-offsets))
        if not np.isfinite(new_normals).all() or violation>1e-6:
            raise ValueError(f'Mesh {identifier}: rebuilt hull does not contain its vertices ({violation})')
        old_normals=np.asarray(convex.face_normal);old_faces=np.asarray(convex.face)
        old_offsets=np.sum(old_faces[:,0]*old_normals,axis=1)
        old_violation=float(np.max(vertices@old_normals.T-old_offsets))
        result[identifier]=convex.replace(face=jp.asarray(vertices[faces]),face_normal=jp.asarray(new_normals),
                                          edge=jp.asarray(edges,dtype=jp.int32),edge_face_normal=jp.asarray(adjacent,dtype=jp.float32))
        assert np.array_equal(np.asarray(result[identifier].vert),vertices)
        audit.append({'mesh_id':identifier,'vertices':len(vertices),'faces':len(faces),'edges':len(edges),
                      'vertices_sha256':hashlib.sha256(vertices.tobytes()).hexdigest(),'vertices_unchanged':True,
                      'previous_support_plane_violation_m':old_violation,'support_plane_violation_m':violation})
    return model.replace(mesh_convex=type(model.mesh_convex)(result)),{
        'policy':POLICY,'scope':'Static topology only; original vertices and rigid-body model unchanged',
        'task_success':False,'meshes':audit}
