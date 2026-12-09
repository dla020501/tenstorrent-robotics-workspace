"""Persistent friction patches, ported from pinned PhysX 5.4.2 preparation.

CPU reference/serialization for the future native solver. This is deliberately
separate from the live MJX contact law: it does not grant TGS execution credit.
Body poses are COM poses, quaternions are xyzw, and normal points B -> A.
The per-contact-manager limits/order are part of the source algorithm.
"""
from dataclasses import dataclass, field
import copy

import numpy as np

MAX_PATCHES = 32
MAX_CONTACTS = 64
SAME_NORMAL = np.float32(.999)
DISABLE_STRONG_FRICTION = 2
END = 65535


def rotate(q, v):
    q = np.asarray(q, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    t = np.float32(2) * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


def inverse_rotate(q, v):
    q = np.asarray(q, dtype=np.float32).copy()
    q[:3] *= -1
    return rotate(q, v)


def quat_product(a, b):
    return np.r_[a[3]*b[:3] + b[3]*a[:3] + np.cross(a[:3], b[:3]),
                 a[3]*b[3] - np.dot(a[:3], b[:3])].astype(np.float32)


@dataclass
class Patch:
    # Packed ABI: [broken,flags,count,static,dynamic,restitution,normalA(3),
    # normalB(3),anchorsA(2,3),anchorsB(2,3),relativeQuaternion(4)].
    values: np.ndarray = field(default_factory=lambda: np.zeros(28, np.float32))

    @property
    def count(self): return int(self.values[2])


@dataclass
class Preparation:
    patches: list
    world_normals: list
    counts: list
    ids: list
    bounds: list
    heads: list
    contacts: list
    overflow: bool = False
    reused: int = 0

    def cookie(self):
        """TGS writes back only patches with actual current contacts."""
        return [copy.deepcopy(p) for p, count in zip(self.patches, self.counts) if count]

    def packed(self):
        output = np.zeros((len(self.patches), 41), np.float32)
        for i, patch in enumerate(self.patches):
            output[i, :28] = patch.values
            # Unused anchors are uninitialized implementation storage upstream.
            for j in range(patch.count, 2):
                output[i, 12+j*3:15+j*3] = 0
                output[i, 18+j*3:21+j*3] = 0
            output[i, 28:31] = self.world_normals[i]
            output[i, 31] = self.counts[i]
            output[i, 32:34] = self.ids[i]
            output[i, 34:40] = np.asarray(self.bounds[i]).ravel()
            output[i, 40] = self.heads[i]
        return output

    def membership(self, count):
        output = np.full(count, -1, np.int32)
        for i, head in enumerate(self.heads):
            while head != END:
                cp = self.contacts[head]
                output[cp['start']:cp['start']+cp['count']] = i
                head = cp['next']
        return output


def prepare(contacts, poses, previous=(), *, correlation_distance=.025,
            friction_offset=.04, rest_distance=0., disable_strong=False):
    """Prepare ONE shape-pair manager, preserving source contact/link order.

    contacts[N,11]: position, normal, signed separation, static, dynamic,
    restitution, flags. Cache overflow is reported, never silently certified.
    Inputs above the upstream contact capacity are rejected before execution.
    """
    c = np.asarray(contacts, dtype=np.float32)
    poses = np.asarray(poses, dtype=np.float32)
    if c.ndim != 2 or c.shape[1] != 11 or len(c) > MAX_CONTACTS:
        raise ValueError('Expected at most 64 contacts with eleven fields')
    if poses.shape != (2, 7) or not np.isfinite(poses).all() or not np.isfinite(c).all():
        raise ValueError('Require finite contacts and two COM poses')
    if any(p.values.shape != (28,) or p.count not in (0, 1, 2) or not np.isfinite(p.values).all() for p in previous):
        raise ValueError('Malformed friction cookie')
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5):
        raise ValueError('COM quaternions must be normalized')
    a, b = poses
    out = Preparation([], [], [], [], [], [], [])
    # setupSolverConstraintStep drops the cookie when there are no contacts.
    if not len(c): return out
    large = np.finfo(np.float32).max / np.float32(4)

    def add(patch, normal):
        out.patches.append(patch); out.world_normals.append(normal)
        out.counts.append(0); out.ids.append([END, END])
        out.bounds.append([np.full(3, large, np.float32), np.full(3, -large, np.float32)])
        out.heads.append(END)

    # getFrictionPatches / pointsAreClose. Normal separation is checked;
    # tangential displacement is intentionally retained as a friction spring.
    if not disable_strong:
        for old in previous:
            v = old.values
            if v[0] or not old.count or int(v[1]) & DISABLE_STRONG_FRICTION: continue
            normal_b_in_a = inverse_rotate(a[3:], rotate(b[3:], v[9:12]))
            if not np.dot(v[6:9], normal_b_in_a) > SAME_NORMAL: continue
            separated = False
            # Match transformInv/transform evaluation order of the source.
            relative_p = inverse_rotate(a[3:], b[:3] - a[:3])
            conjugate_a = np.r_[-a[3:6], a[6]].astype(np.float32)
            relative_q = quat_product(conjugate_a, b[3:])
            for j in range(old.count):
                local_b = v[18+j*3:21+j*3]
                delta = v[12+j*3:15+j*3] - (relative_p + rotate(relative_q, local_b))
                if not abs(np.dot(delta, v[6:9])) < np.float32(correlation_distance):
                    separated = True; break
            if separated: continue
            if len(out.patches) == MAX_PATCHES:
                out.overflow = True; break
            add(copy.deepcopy(old), rotate(a[3:], v[6:9])); out.reused += 1

    # createContactPatches: only consecutive normals/materials merge here.
    for i, contact in enumerate(c):
        if out.contacts:
            cp = out.contacts[-1]; first = c[cp['start']]
            same = np.array_equal(contact[7:10], first[7:10]) and np.dot(contact[3:6], first[3:6]) >= SAME_NORMAL
        else: same = False
        if same:
            cp['count'] += 1
            cp['lo'] = np.minimum(cp['lo'], contact[:3]); cp['hi'] = np.maximum(cp['hi'], contact[:3])
        else:
            out.contacts.append(dict(start=i, count=1, next=0, flags=int(contact[10]),
                                     lo=contact[:3].copy(), hi=contact[:3].copy()))

    # correlatePatches: prepend the contact-patch list, reuse the first match.
    for i, cp in enumerate(out.contacts):
        contact = c[cp['start']]; normal = contact[3:6]
        match = next((j for j, p in enumerate(out.patches)
                      if np.dot(normal, out.world_normals[j]) >= SAME_NORMAL
                      and np.array_equal(p.values[3:6], contact[7:10])), None)
        if match is None:
            if len(out.patches) == MAX_PATCHES:
                out.overflow = True; continue
            match = len(out.patches); p = Patch()
            p.values[1] = cp['flags']; p.values[3:6] = contact[7:10]
            p.values[6:9] = inverse_rotate(a[3:], normal)
            p.values[9:12] = inverse_rotate(b[3:], normal)
            p.values[24:] = quat_product(np.r_[-a[3:6], a[6]], b[3:])
            add(p, normal.copy())
        out.bounds[match][0] = np.minimum(out.bounds[match][0], cp['lo'])
        out.bounds[match][1] = np.maximum(out.bounds[match][1], cp['hi'])
        out.counts[match] += cp['count']; cp['next'] = out.heads[match]; out.heads[match] = i

    # growPatches: source farthest-anchor heuristic, including its cached-one
    # anchor semantics and strict separation/epsilon comparisons.
    threshold = np.float32(friction_offset) + np.float32(rest_distance)
    for i, p in enumerate(out.patches):
        v = p.values
        if p.count == 2 or out.heads[i] == END:
            diagonal = out.bounds[i][1] - out.bounds[i][0]
            anchor_delta = v[12:15] - v[15:18]
            if not out.counts[i] or np.dot(anchor_delta, anchor_delta)*np.float32(4) >= np.dot(diagonal, diagonal): continue
            v[2] = 0
        anchors = [a[:3] + rotate(a[3:], v[12:15])] if p.count == 1 else []
        distance = np.float32(0); head = out.heads[i]
        while head != END:
            cp = out.contacts[head]
            for j in range(cp['start'], cp['start']+cp['count']):
                point = c[j, :3]
                if not c[j, 6] < threshold: continue
                if not anchors:
                    anchors.append(point.copy()); out.ids[i][0] = j
                elif len(anchors) == 1:
                    delta = point - anchors[0]; distance = np.dot(delta, delta)
                    if distance > np.float32(1e-8):
                        anchors.append(point.copy()); out.ids[i][1] = j
                else:
                    delta0 = point-anchors[0]; delta1 = point-anchors[1]
                    d0, d1 = np.dot(delta0, delta0), np.dot(delta1, delta1)
                    if d0 > d1:
                        if d0 > distance: anchors[1] = point.copy(); out.ids[i][1] = j; distance = d0
                    elif d1 > distance:
                        anchors[0] = point.copy(); out.ids[i][0] = j; distance = d1
            head = cp['next']
        for j in range(p.count, len(anchors)):
            v[12+j*3:15+j*3] = inverse_rotate(a[3:], anchors[j]-a[:3])
            v[18+j*3:21+j*3] = inverse_rotate(b[3:], anchors[j]-b[:3])
        if not anchors: v[12:15] = v[18:21] = 0
        v[2] = len(anchors)
    return out
