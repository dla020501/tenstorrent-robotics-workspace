"""Complete coplanar hull polygons without MJX's vertex downsampling.

Static model preprocessing only. Every original vertex and rigid-body field is
preserved. Triangulated support planes alone are insufficient for selecting a
complete reference/incident contact face on a cylindrical cap.
"""
import hashlib

import numpy as np

POLICY='full-vertex-complete-coplanar-polygons-v1'


def rebuild_polygons(model,identifiers=(16,18,19)):
    import jax.numpy as jp
    from scipy.spatial import ConvexHull
    from mujoco.mjx._src.mesh import _convex_hull_2d
    meshes=list(model.mesh_convex);audit=[]
    for identifier in identifiers:
        old=meshes[identifier];vertices=np.asarray(old.vert);points=vertices.astype('float64');hull=ConvexHull(points)
        groups=[]
        # Tolerance only groups numerically coplanar STATIC hull triangles; it
        # never shifts a vertex, collision margin, distance or runtime branch.
        spacing=float(np.spacing(np.float32(np.max(abs(points)))))
        plane_tolerance=max(8*spacing,1e-12)
        for triangle,equation in zip(hull.simplices,hull.equations):
            found=None
            for group in groups:
                if np.linalg.norm(equation[:3]-group['normal'])<1e-7 and abs(equation[3]-group['offset'])<=plane_tolerance:
                    candidate=group['vertices']|set(map(int,triangle))
                    if np.max(abs(points[list(candidate)]@group['normal']+group['offset']))<=plane_tolerance:
                        found=group;break
            if found is None:
                groups.append(dict(normal=equation[:3],offset=equation[3],vertices=set(map(int,triangle))))
            else:found['vertices'].update(map(int,triangle))
        polygons=[];normals=[]
        for group in groups:
            ids=np.array(sorted(group['vertices']),dtype='int32')
            local=_convex_hull_2d(points[ids],group['normal'])
            face=ids[local];normal=group['normal']
            cross=np.cross(points[face[1]]-points[face[0]],points[face[2]]-points[face[0]])
            if np.dot(cross,normal)<=0:face=face[::-1]
            polygons.append(face);normals.append(normal)
        normals=np.asarray(normals,dtype='float32');width=max(map(len,polygons))
        padded=np.array([np.pad(p,(0,width-len(p)),mode='edge') for p in polygons],dtype='int32')
        edge_faces={}
        for i,face in enumerate(polygons):
            for a,b in zip(face,np.roll(face,-1)):
                key=tuple(sorted((int(a),int(b))));edge_faces.setdefault(key,[]).append(i)
        if any(len(f)!=2 for f in edge_faces.values()):raise ValueError('Merged hull is not a closed two-sided edge mesh')
        edges=np.array(list(edge_faces),dtype='int32');adjacent=np.array([[normals[i] for i in fs] for fs in edge_faces.values()],dtype='float32')
        face_points=vertices[padded];offsets=np.einsum('ij,ij->i',face_points[:,0],normals)
        violation=float((vertices@normals.T-offsets).max())
        if violation>1e-6:raise ValueError('Merged polygon is not a support face')
        meshes[identifier]=old.replace(face=jp.asarray(face_points),face_normal=jp.asarray(normals),
            edge=jp.asarray(edges),edge_face_normal=jp.asarray(adjacent))
        np.testing.assert_array_equal(meshes[identifier].vert,old.vert)
        audit.append(dict(mesh_id=identifier,vertices=len(vertices),faces=len(polygons),edges=len(edges),maximum_face_vertices=width,
            vertices_unchanged=True,vertices_sha256=hashlib.sha256(vertices.tobytes()).hexdigest(),support_plane_violation_m=violation,
            static_coplanarity_tolerance=plane_tolerance))
    return model.replace(mesh_convex=type(model.mesh_convex)(meshes)),dict(policy=POLICY,meshes=audit,task_success=False)
