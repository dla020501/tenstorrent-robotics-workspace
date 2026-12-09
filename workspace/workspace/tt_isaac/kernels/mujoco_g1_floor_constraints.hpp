#pragma once
#include "mujoco_g1_smooth_port.hpp"
#include "mujoco_g1_constraint_solve.hpp"

namespace g1_constraints {
struct Contact {
    double distance, point[3], frame[9];
};

inline bool collide_floor(Contact& contact, const double* floor_pos, const double* floor_mat,
                          const double* center, const double* tangent, double radius, double margin) {
    namespace fk = mujoco_precision_fk;
    double* frame = contact.frame;
    for (int i = 0; i < 3; ++i) frame[i] = floor_mat[3*i+2];
    const double offset[] = {center[0]-floor_pos[0], center[1]-floor_pos[1], center[2]-floor_pos[2]};
    const double depth = fk::mju_dot3(offset, frame);
    if (depth > margin + radius) return false;
    contact.distance = depth - radius;
    for (int i = 0; i < 3; ++i) {
        contact.point[i] = center[i] + frame[i]*(-contact.distance/2.-radius);
        frame[3+i] = tangent ? tangent[i] : 0.;
    }
    mujoco_precision::mju_normalize3(frame);
    if (fk::mju_dot3(frame+3, frame+3) < 0.25) {
        fk::mju_zero3(frame+3);
        frame[frame[1] < 0.5 && frame[1] > -0.5 ? 4 : 5] = 1.;
    }
    const double projection = fk::mju_dot3(frame, frame+3);
    for (int i = 0; i < 3; ++i) frame[3+i] -= projection*frame[i];
    mujoco_precision::mju_normalize3(frame+3);
    mujoco_g1_smooth::mju_cross(frame+6, frame, frame+3);
    return true;
}

inline void floor_rows(Row* rows, const Contact& c, int last_dof, const int* parent,
                       const double* center_of_mass, const double* cdof, const double* velocity,
                       const double* config, double dt, double impratio) {
    namespace fk = mujoco_precision_fk;
    const double friction0 = config[2], friction1 = config[3], invweight = config[4];
    double direction[3];
    fk::mju_sub3(direction, c.point, center_of_mass);
    for (int k = 0; k < 4; ++k)
        fk::mju_zero(rows[k].jac, nv);
    for (int i = last_dof; i >= 0; i = parent[i]) {
        double xyz[3];
        mujoco_g1_smooth::mju_cross(xyz, cdof+6*i, direction);
        for (int k = 0; k < 3; ++k) xyz[k] += cdof[6*i+3+k];
        const double normal = fk::mju_dot3(c.frame, xyz);
        const double y = friction0*fk::mju_dot3(c.frame+3, xyz);
        const double z = friction1*fk::mju_dot3(c.frame+6, xyz);
        rows[0].jac[i] = normal + y;
        rows[1].jac[i] = normal - y;
        rows[2].jac[i] = normal + z;
        rows[3].jac[i] = normal - z;
    }
    const double mu = friction0*sqrt(1./impratio);
    for (int k = 0; k < 4; ++k)
        parameters(rows[k], config+5, c.distance, config[1], invweight*(1.+friction0*friction0),
                   dt, velocity, 0., 2.*mu*mu);
}
}
