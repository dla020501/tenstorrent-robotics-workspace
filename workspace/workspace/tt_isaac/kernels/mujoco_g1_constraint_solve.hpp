#pragma once
#include "mujoco_precision_implicit.hpp"

namespace g1_constraints {
constexpr int nv = 35, max_rows = 160;
struct Row {
    double jac[nv], weight, reference, loss;
};

inline double dot(const double* a, const double* b) {
    return mujoco_precision_implicit::mju_dot(a, b, nv);
}

inline double row_force(const Row& row, double residual, bool& quadratic) {
    const double f = -row.weight*residual;
    if (row.loss > 0.) {
        quadratic = f > -row.loss && f < row.loss;
        return f < -row.loss ? -row.loss : f > row.loss ? row.loss : f;
    }
    quadratic = residual < 0.;
    return quadratic ? f : 0.;
}

inline double objective(const Row* rows, int count, const double* mass,
                        const double* smooth, const double* x) {
    double cost = 0.;
    for (int i = 0; i < nv; ++i) cost += (0.5*dot(mass+i*nv, x) - smooth[i])*x[i];
    for (int r = 0; r < count; ++r) {
        const Row& row = rows[r];
        const double residual = dot(row.jac, x)-row.reference;
        bool quadratic;
        const double f = row_force(row, residual, quadratic);
        if (quadratic) cost += 0.5*row.weight*residual*residual;
        else if (row.loss > 0.) cost -= (0.5*f*f/row.weight + f*residual);
    }
    return cost;
}

struct Work {
    Row rows[max_rows];
    double mass[nv*nv], factor[nv*nv], reaction[nv], direction[nv], gradient[nv];
    double residual[max_rows], slope[max_rows];
};

inline int solve(Work& w, int count, const double* smooth, double* x, const double* warm,
                 double& stationarity) {
    namespace impl = mujoco_precision_implicit;
    constexpr double minimum = 1e-15;
    impl::mju_copy(w.factor, w.mass, nv*nv);
    if (impl::mju_cholFactor(w.factor, nv, minimum) != nv) return -1;
    impl::mju_cholSolve(x, w.factor, smooth, nv);
    if (objective(w.rows, count, w.mass, smooth, warm) < objective(w.rows, count, w.mass, smooth, x))
        impl::mju_copy(x, warm, nv);

    for (int iteration = 0; iteration < 80; ++iteration) {
        impl::mju_copy(w.factor, w.mass, nv*nv);
        for (int i = 0; i < nv; ++i) w.reaction[i] = 0.;
        for (int r = 0; r < count; ++r) {
            const Row& row = w.rows[r];
            w.residual[r] = dot(row.jac, x) - row.reference;
            bool quadratic;
            const double force = row_force(row, w.residual[r], quadratic);
            for (int i = 0; i < nv; ++i) {
                const double j = row.jac[i];
                if (!j) continue;
                w.reaction[i] += j*force;
                if (quadratic) {
                    const double scale = row.weight*j;
                    for (int k = 0; k <= i; ++k)
                        w.factor[i*nv+k] += scale*row.jac[k];
                }
            }
        }
        stationarity = 0.;
        for (int i = 0; i < nv; ++i) {
            w.gradient[i] = dot(w.mass+i*nv, x) - smooth[i] - w.reaction[i];
            stationarity = fmax(stationarity, fabs(w.gradient[i]));
            w.direction[i] = -w.gradient[i];
        }
        if (stationarity < 1e-8) return iteration;
        if (impl::mju_cholFactor(w.factor, nv, minimum) != nv) return -2;
        impl::mju_cholSolve(w.direction, w.factor, w.direction, nv);

        // The derivative along a direction is monotone and piecewise linear.
        // Locate its zero inside the unit Newton step, or take the unit step.
        double linear = 0., curvature = 0.;
        for (int i = 0; i < nv; ++i) {
            linear += (dot(w.mass+i*nv, x)-smooth[i])*w.direction[i];
            curvature += dot(w.mass+i*nv, w.direction)*w.direction[i];
        }
        for (int r = 0; r < count; ++r) w.slope[r] = dot(w.rows[r].jac, w.direction);
        double lo = 0., hi = 1.;
        double alpha = 1.;
        for (int line = 0; line < 30; ++line) {
            double derivative = linear + alpha*curvature;
            double h = curvature;
            for (int r = 0; r < count; ++r) {
                bool quadratic;
                const double f = row_force(w.rows[r], w.residual[r] + alpha*w.slope[r], quadratic);
                derivative -= f*w.slope[r];
                if (quadratic) h += w.rows[r].weight*w.slope[r]*w.slope[r];
            }
            if ((!line && derivative <= 0.) || fabs(derivative) < 1e-22 || hi-lo < 1e-8) break;
            if (derivative > 0.) hi = alpha;
            else lo = alpha;
            const double next = alpha - derivative/h;
            alpha = next > lo && next < hi ? next : 0.5*(lo+hi);
        }
        for (int i = 0; i < nv; ++i) x[i] += alpha*w.direction[i];
    }
    return -3;
}

inline void parameters(Row& row, const double* sol, double dist, double margin,
                       double invweight, double dt, const double* velocity, double loss,
                       double pyramid_scale = 1.) {
    const double time_constant = fmax(sol[0], 2.*dt);
    const double lower = sol[2], upper = sol[3], width = sol[4], midpoint = sol[5];
    const double x = width > 1e-15 ? fabs((dist-margin)/width) : 0.;
    double impedance = 0.5*(lower+upper);
    if (lower != upper && width > 1e-15) {
        if (x >= 1.) impedance = upper;
        else {
            const double y = sol[6] == 1. ? x : x <= midpoint
                ? x*x/midpoint : 1. - (1.-x)*(1.-x)/(1.-midpoint);
            impedance = lower + y*(upper-lower);
        }
    }
    const double k = loss > 0. ? 0. : 1./fmax(1e-15, upper*upper*time_constant*time_constant*sol[1]*sol[1]);
    const double b = 2./fmax(1e-15, upper*time_constant);
    row.reference = -b*dot(row.jac, velocity) - k*impedance*(dist-margin);
    row.weight = 1./(pyramid_scale*fmax(1e-15, (1.-impedance)*invweight/impedance));
    row.loss = loss;
}
}
