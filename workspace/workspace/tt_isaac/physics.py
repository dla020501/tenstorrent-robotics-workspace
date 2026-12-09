"""A deliberately small physical model, shared configuration and CPU oracle."""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    execution_mode: str = "eager"
    trace_batch: int = 6
    scenario: str = "drop"
    friction: float = 0.3
    horizontal_speed: float = 2.0
    mass_ratio: float = 1.0
    joint_mass: float = 1.0
    joint_stiffness: float = 8.0
    joint_damping: float = 0.4
    joint_limit: float = 1.5
    joint_displacement: float = 0.8
    joint_force: float = 0.0
    environments: int = 1024
    steps: int = 360
    dt: float = 1 / 120
    gravity: float = -9.81
    restitution: float = 0.65
    half_extent: float = 0.5
    ground_z: float = 0.0
    sleep_speed: float = 0.2
    seed: int = 42
    device_id: int = 0
    sample_every: int = 6

    def validate(self):
        import math
        if not 1 <= self.environments <= 8192 or not 1 <= self.steps <= 2000:
            raise ValueError("environments 1..8192; steps 1..2000")
        if self.scenario not in {"drop", "slide", "projectile", "collision", "prismatic"}:
            raise ValueError("Unknown scenario")
        if self.execution_mode not in {"eager", "reuse", "trace", "fused"}:
            raise ValueError("Unknown execution mode")
        if self.execution_mode != "eager" and self.scenario not in {"collision", "prismatic"}:
            raise ValueError("Optimized execution currently supports collision and prismatic only")
        if self.execution_mode == "fused" and self.scenario != "prismatic":
            raise ValueError("Fused execution currently supports prismatic only")
        if not 1 <= self.trace_batch <= 32:
            raise ValueError("trace batch must be 1..32")
        if not all(math.isfinite(v) for k, v in asdict(self).items() if k not in {"scenario", "execution_mode"}):
            raise ValueError("All parameters must be finite")
        if not 0 <= self.friction <= 2 or not 0 <= self.horizontal_speed <= 10:
            raise ValueError("friction 0..2; horizontal speed 0..10 m/s")
        if not 0.1 <= self.mass_ratio <= 10 or not 0.1 <= self.joint_mass <= 10:
            raise ValueError("mass ratio and joint mass must be 0.1..10")
        if not 0 <= self.joint_stiffness <= 1000 or not 0 <= self.joint_damping <= 20:
            raise ValueError("joint stiffness 0..1000; damping 0..20")
        if not 0.1 <= self.joint_limit <= 5 or abs(self.joint_force) > 50:
            raise ValueError("joint limit 0.1..5 m; force -50..50 N")
        if self.scenario == "prismatic":
            if abs(self.joint_displacement) > self.joint_limit:
                raise ValueError("Initial joint displacement exceeds travel limit")
            if self.dt * math.sqrt(self.joint_stiffness / self.joint_mass) > 0.3:
                raise ValueError("Increase physics frequency for this joint stiffness/mass")
            if self.dt * self.joint_damping / self.joint_mass > 0.5:
                raise ValueError("Increase physics frequency for this joint damping/mass")
        if not 1 / 1000 <= self.dt <= 1 / 30:
            raise ValueError("dt must be between 0.001 and 1/30 seconds")
        if not -30 <= self.gravity <= 0 or not 0 <= self.restitution <= 1:
            raise ValueError("gravity -30..0; restitution 0..1")
        if self.half_extent <= 0 or self.sleep_speed < 0:
            raise ValueError("positive size and nonnegative sleep speed required")
        if not 1 <= self.sample_every <= 120 or not 0 <= self.device_id <= 31:
            raise ValueError("Invalid sampling interval or device ID")
        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("Invalid random seed")
        return self

    @property
    def floor(self):
        return self.ground_z + self.half_extent

    @property
    def bodies_per_environment(self):
        return 2 if self.scenario == "collision" else 1


def initial_state(config):
    rng = np.random.default_rng(config.seed)
    z = (config.floor + rng.uniform(0.5, 3.0, config.environments)).astype(np.float32)
    v = np.zeros_like(z)
    return z, v


def initial_spatial_state(config):
    """World-space xyz state; one independent, fixed-orientation cube per lane."""
    z, _ = initial_state(config)
    indices = np.arange(config.environments)
    columns = int(np.ceil(np.sqrt(config.environments)))
    spacing = lane_spacing(config)
    position = np.column_stack(((indices % columns) * spacing,
                                (indices // columns) * spacing, z)).astype(np.float32)
    velocity = np.zeros_like(position)
    if config.scenario == "prismatic":
        position = joint_anchors(config)
        position[:, 0] += np.float32(config.joint_displacement)
        return position, velocity
    if config.scenario == "collision":
        position[:, 2] = config.floor
        pair_position = np.repeat(position[:, None, :], 2, axis=1)
        pair_position[:, 0, 0] -= 1.0
        pair_position[:, 1, 0] += 1.0
        pair_velocity = np.zeros_like(pair_position)
        pair_velocity[:, 0, 0] = config.horizontal_speed
        pair_velocity[:, 1, 0] = -config.horizontal_speed
        return pair_position, pair_velocity
    if config.scenario != "drop":
        # A deterministic direction fan exercises both tangential components.
        angle = np.linspace(-0.7, 0.7, config.environments, dtype=np.float32)
        velocity[:, 0] = config.horizontal_speed * np.cos(angle)
        velocity[:, 1] = config.horizontal_speed * np.sin(angle)
    if config.scenario == "slide":
        position[:, 2] = config.floor
    return position, velocity


def lane_spacing(config):
    """Keep independently simulated lanes apart even in the exported scene."""
    if config.scenario == "drop":
        return 2.0
    if config.scenario == "prismatic":
        return 2 * config.joint_limit + 2
    if config.scenario == "collision":
        # Opposing equal-speed bodies span at most four speed*time units.
        return max(6.0, 4 * config.horizontal_speed * config.steps * config.dt + 4.0)
    return max(4.0, 2 * config.horizontal_speed * config.steps * config.dt + 2.0)


def joint_anchors(config):
    indices = np.arange(config.environments)
    columns = int(np.ceil(np.sqrt(config.environments)))
    return np.column_stack(((indices % columns) * lane_spacing(config),
                            (indices // columns) * lane_spacing(config),
                            np.full(config.environments, config.floor + 1.5))).astype(np.float32)


def reference_step(z, v, config, anchors=None):
    """Semi-implicit Euler, unilateral floor projection and impact restitution.

    The host oracle never supplies state to the NPU after initialization.
    """
    if config.scenario == "collision":
        return pair_reference_step(z, v, config)
    if config.scenario == "prismatic":
        return joint_reference_step(z, v, config, anchors)
    if z.ndim == 2:
        return spatial_reference_step(z, v, config)
    v_free = v + np.float32(config.gravity * config.dt)
    z_free = z + v_free * np.float32(config.dt)
    hit = (z_free <= np.float32(config.floor)) & (v_free < 0)
    rebound = np.where(np.abs(v_free) <= config.sleep_speed, 0,
                       -np.float32(config.restitution) * v_free)
    return np.maximum(z_free, np.float32(config.floor)), np.where(hit, rebound, v_free)


def spatial_reference_step(position, velocity, config):
    """Independent NumPy Coulomb impulse oracle with no speed reversal.

    Plane contact supplies normal impulse Jn = vz_after - vz_free (mass=1).
    The tangential impulse magnitude is min(speed, mu*Jn). Integration uses
    post-impulse horizontal velocity; vertical integration is semi-implicit.
    """
    # The scalar integrator is shared by all translational model variants.
    from dataclasses import replace
    scalar_config = replace(config, scenario="drop")
    z, vz = reference_step(position[:, 2], velocity[:, 2], scalar_config)
    free_vz = velocity[:, 2] + np.float32(config.gravity * config.dt)
    normal_impulse = np.maximum(vz - free_vz, np.float32(0))
    tangent = velocity[:, :2]
    speed = np.sqrt(np.sum(tangent * tangent, axis=1))
    budget = np.float32(config.friction) * normal_impulse
    # Division only on active components gives a reference independent of the
    # NPU's guarded reciprocal implementation.
    factor = np.zeros_like(speed)
    moving = speed > 0
    factor[moving] = np.maximum(0, (speed[moving] - budget[moving]) / speed[moving])
    lateral = tangent * factor[:, None]
    new_position = position.copy()
    new_position[:, :2] += lateral * np.float32(config.dt)
    new_position[:, 2] = z
    return new_position, np.column_stack((lateral, vz))


def pair_reference_step(position, velocity, config):
    """Mass-weighted, frictionless normal impulse for one AABB pair per lane."""
    shape = position.shape
    p, v = spatial_reference_step(position.reshape(-1, 3), velocity.reshape(-1, 3), config)
    p, v = p.reshape(shape), v.reshape(shape)
    separation = p[:, 1] - p[:, 0]
    penetration = np.float32(2*config.half_extent) - np.abs(separation)
    contact = np.all(penetration >= 0, axis=1)
    axis = np.argmin(penetration, axis=1)
    normal = np.zeros((len(p), 3), np.float32)
    rows = np.arange(len(p))
    normal[rows, axis] = np.where(separation[rows, axis] >= 0, 1, -1)
    closing = np.sum((v[:, 1] - v[:, 0]) * normal, axis=1)
    inverse_b = np.float32(1/config.mass_ratio)
    inverse_sum = np.float32(1) + inverse_b
    impulse = np.where(contact & (closing < 0),
                       -(1+np.float32(config.restitution))*closing/inverse_sum, 0)
    v[:, 0] -= impulse[:, None] * normal
    v[:, 1] += inverse_b * impulse[:, None] * normal
    correction = np.where(contact, penetration[rows, axis]/inverse_sum, 0)
    p[:, 0] -= correction[:, None] * normal
    p[:, 1] += inverse_b * correction[:, None] * normal
    return p, v


def joint_reference_step(position, velocity, config, anchors=None):
    """Float64 oracle for an anchored prismatic mass/spring/damper."""
    anchor = joint_anchors(config) if anchors is None else anchors
    q = position[:, 0].astype(np.float64) - anchor[:, 0]
    w = velocity[:, 0].astype(np.float64)
    w += (config.joint_force - config.joint_stiffness*q - config.joint_damping*w) * config.dt/config.joint_mass
    q += w * config.dt
    stopped = ((q >= config.joint_limit) & (w > 0)) | ((q <= -config.joint_limit) & (w < 0))
    q = np.clip(q, -config.joint_limit, config.joint_limit)
    w[stopped] = 0
    p = anchor.astype(np.float64).copy()
    p[:, 0] += q
    v = np.zeros_like(p); v[:, 0] = w
    return p, v
