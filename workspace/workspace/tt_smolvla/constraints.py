"""실제 MuJoCo 시뮬레이션으로 관절·손끝 궤적 오차와 행동 기울기를 구한다.

LIBERO 행동 7개 값은 손끝 이동 3개·회전 3개·그리퍼 명령 1개이다.
이를 OSC_POSE 제어기로 실행한 뒤, 관절각 7개와 손끝 위치 3개를 측정한다.
MuJoCo를 자동 미분하는 대신 행동을 +epsilon, -epsilon으로 바꾸어 다시 실행한다.
두 결과의 차이를 2*epsilon으로 나누는 중앙 차분으로 행동의 영향을 근사한다.
각 행동 직전 상태를 저장해, 바뀐 행동 이후 구간만 다시 실행하도록 계산을 줄인다.
접촉·명령 제한·그리퍼의 불연속 때문에 이 기울기는 유한 차분에 의한 근사값이다.
"""
import hashlib
import multiprocessing
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .runtime import ROOT


class ConstraintSimulator:
    """CPU 물리 환경과 행동 섭동 재실행을 위한 작업 프로세스 풀을 관리한다."""
    def __init__(self, suite="libero_spatial", epsilon=0.0001, workers=0):
        """작업별 환경 캐시와 중앙 차분 간격 epsilon, 선택적 병렬 작업 풀을 준비한다."""
        from libero.libero import benchmark

        suites = [suite] if isinstance(suite, str) else list(suite)
        self.task_suites = {name: benchmark.get_benchmark_dict()[name](task_order_index=0) for name in suites}
        self.default_suite = suites[0]
        self.envs = {}
        self.model_ids = {}
        self.model_sources = {}
        self.epsilon = epsilon
        self.rollout_count = 0
        # workers는 CPU 프로세스 수이다. 각 프로세스는 자기 MuJoCo 환경을 사용한다.
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) if workers else None

    def env(self, task_id, suite=None):
        """작업별 물리 환경을 처음 쓸 때 만들며 카메라와 렌더링은 끈다."""
        suite = suite or self.default_suite
        key = (suite, task_id)
        if key not in self.envs:
            from libero.libero.envs.env_wrapper import ControlEnv

            task = self.task_suites[suite].get_task(task_id)
            bddl = ROOT / "third_party/LIBERO/libero/libero/bddl_files" / task.problem_folder / task.bddl_file
            # 제약 손실에는 숫자 상태만 필요하므로 영상 생성 비용을 없앤다.
            env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False,
                             has_offscreen_renderer=False, camera_names=[],
                             ignore_done=True)
            env.reset()
            self.envs[key] = env
        return self.envs[key]

    def ensure_model(self, task_id, suite, xml):
        """시연 당시 XML의 수치를 보존하며 자산 파일 경로를 현재 설치 위치에 맞춘다."""
        env = self.env(task_id, suite)
        key = (suite, task_id)
        # 시연의 XML 수치를 그대로 보존한다. get_xml()로 다시 만들면 일부 상수가
        # 반올림되어 접촉이 있는 궤적이 달라질 수 있으므로 자산 경로만 고친다.
        import robosuite

        tree = ET.fromstring(xml)
        for asset in tree.findall("./asset/*"):
            path = asset.get("file")
            if path is None:
                continue
            if "/robosuite/" in path:
                path = str(Path(robosuite.__file__).parent / path.split("/robosuite/")[-1])
            elif "/assets/" in path:
                path = str(ROOT / "third_party/LIBERO/libero/libero/assets" / path.split("/assets/")[-1])
            if not Path(path).is_file():
                raise FileNotFoundError(f"Recorded simulator asset not found: {path}")
            asset.set("file", path)
        mapped = ET.tostring(tree, encoding="unicode")
        identity = hashlib.sha256(mapped.encode()).hexdigest()
        if self.model_ids.get(key) != identity:
            env.reset_from_xml_string(mapped)
            self.model_ids[key] = identity
            self.model_sources[key] = mapped
        return env

    def restore(self, env, state, snapshot=None):
        """저장 상태와 제어기 목표·그리퍼 누적값·물리 solver의 시작값을 복원한다."""
        if snapshot is not None and "model" in snapshot:
            for name, value in snapshot["model"].items():
                getattr(env.sim.model, name)[:] = value
        env.set_init_state(state)
        env.sim.data.ctrl[:] = 0 if snapshot is None else snapshot["ctrl"]
        env.sim.data.qacc_warmstart[:] = 0 if snapshot is None else snapshot["warmstart"]
        env.env.done = False
        env.env.timestep = 0
        env.env.cur_time = float(state[0])
        for index, robot in enumerate(env.robots):
            robot.controller.update(force=True)
            if snapshot is None:
                robot.controller.reset_goal()
                # HDF5에는 그리퍼 제어기의 누적 명령이 없다.
                # 기록된 손가락 위치로 초기화하여 복원 직후 그리퍼가
                # 임의의 중간 위치로 움직이는 현상을 줄인다.
                qpos = env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes]
                ranges = env.sim.model.actuator_ctrlrange[robot._ref_joint_gripper_actuator_indexes]
                low, high = ranges[:, 0], ranges[:, 1]
                robot.gripper.current_action = np.clip((qpos - (low + high)/2) / ((high - low)/2), -1, 1)
            else:
                robot.gripper.current_action = snapshot["grippers"][index].copy()
                robot.controller.goal_pos = snapshot["goal_pos"][index].copy()
                robot.controller.goal_ori = snapshot["goal_ori"][index].copy()
                robot.controller.initial_joint = snapshot["initial_joint"][index].copy()
        if snapshot is not None:
            # 위의 제어기 update는 mj_forward를 호출해 solver의 warmstart 값을 바꾼다.
            # warmstart는 다음 물리 계산의 초기 추정값이므로 마지막에 다시 복원해
            # 저장 당시 상태에서 정확히 다음 제어 step을 시작하도록 한다.
            env.sim.data.qacc_warmstart[:] = snapshot["warmstart"]

    def snapshot(self, env):
        """중간 행동 직전의 물리 상태와 제어기 이력을 복사해 이후 재실행에 사용한다."""
        return {"state": env.sim.get_state().flatten().copy(),
                "ctrl": env.sim.data.ctrl.copy(), "warmstart": env.sim.data.qacc_warmstart.copy(),
                "grippers": [robot.gripper.current_action.copy() for robot in env.robots],
                "goal_pos": [robot.controller.goal_pos.copy() for robot in env.robots],
                "goal_ori": [robot.controller.goal_ori.copy() for robot in env.robots],
                "initial_joint": [robot.controller.initial_joint.copy() for robot in env.robots]}

    def step(self, env, action):
        """행동 하나를 실행하고 [관절각 7개, 손끝 위치 3개]를 반환한다."""
        env.step(np.asarray(action, dtype=np.float64).clip(-1, 1))
        # 관측 캐시에는 이전 시간값이 남을 수 있으므로 실제 물리 상태를 직접 읽는다.
        # site_xpos는 LIBERO가 step 끝에 제공하는 손끝 위치와 시점이 맞는다.
        # 여기서 mj_forward를 추가 호출하면 HDF5 정답과 측정 시점이
        # 물리 적분 한 구간만큼 어긋나므로 다시 호출하지 않는다.
        robot = env.robots[0]
        joints = env.sim.data.qpos[robot._ref_joint_pos_indexes].copy()
        eef = env.sim.data.site_xpos[robot.eef_site_id].copy()
        self.rollout_count += 1
        return np.concatenate([joints, eef]).astype(np.float64)

    def rollout(self, task_id, state, action, suite=None):
        """원래 상태로 복원한 뒤 행동 하나를 실행한다."""
        env = self.env(int(task_id), suite)
        self.restore(env, state)
        return self.step(env, action)

    def trajectory(self, task_id, state, actions, suite=None, checkpoints=False, snapshot=None):
        """행동들을 순서대로 실행하며 상태 궤적과 선택적으로 각 행동 직전 상태를 모은다."""
        env = self.env(int(task_id), suite)
        self.restore(env, state, snapshot=snapshot)
        outputs, prefixes = [], []
        for action in actions:
            if checkpoints:
                prefixes.append(self.snapshot(env))
            outputs.append(self.step(env, action))
        result = np.stack(outputs)
        return (result, prefixes) if checkpoints else result

    def differentiable_step(self, actions, task_ids, states):
        """한 행동의 시뮬레이션을 PyTorch 계산 그래프에 연결한다."""
        return _SimulatorStep.apply(actions, task_ids, states, self)

    def differentiable_trajectory(self, actions, task_ids, states, suites, model_xmls=None):
        """연속 행동의 시뮬레이션을 연결해 물리 손실 기울기가 모델까지 전달되게 한다."""
        return _SimulatorTrajectory.apply(actions, task_ids, states, suites, model_xmls, self)

    def close(self):
        """병렬 작업이 정리될 때까지 기다리고 캐시된 물리 환경을 닫는다."""
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        for env in self.envs.values():
            env.close()
        self.envs.clear()


class _SimulatorStep(torch.autograd.Function):
    """단일 행동에 대한 중앙 차분을 PyTorch 역전파와 연결한다."""
    @staticmethod
    def forward(ctx, actions, task_ids, states, simulator):
        """7개 행동 좌표를 각각 바꿔 출력 10개 값에 대한 10×7 야코비안을 구한다."""
        predictions, jacobians = [], []
        for action, task_id, state in zip(actions.detach().cpu().numpy(), task_ids, states, strict=True):
            predictions.append(simulator.rollout(task_id, state, action))
            # 야코비안의 [출력 좌표, 행동 좌표] 값은 그 행동을 조금 바꿨을 때의 상태 변화율이다.
            jacobian = np.empty((10, 7), dtype=np.float64)
            for coordinate in range(7):
                perturbation = np.zeros(7)
                perturbation[coordinate] = simulator.epsilon
                plus = simulator.rollout(task_id, state, action + perturbation)
                minus = simulator.rollout(task_id, state, action - perturbation)
                jacobian[:, coordinate] = (plus - minus) / (2 * simulator.epsilon)
            jacobians.append(jacobian)
        ctx.save_for_backward(torch.tensor(np.stack(jacobians), dtype=actions.dtype))
        return torch.tensor(np.stack(predictions), dtype=actions.dtype)

    @staticmethod
    def backward(ctx, gradient):
        """출력의 손실 기울기와 야코비안을 곱해 행동 7개 값의 기울기를 구한다."""
        (jacobian,) = ctx.saved_tensors
        action_gradient = torch.einsum("bo,boa->ba", gradient, jacobian)
        return action_gradient, None, None, None


class _SimulatorTrajectory(torch.autograd.Function):
    """여러 행동을 실행한 궤적과 그에 대한 역전파를 연결한다."""
    @staticmethod
    def forward(ctx, actions, task_ids, states, suites, model_xmls, simulator):
        """시연 XML을 적용하고 원래 궤적 및 각 행동 직전 상태를 저장한다."""
        ctx.actions = actions.detach().cpu().double().numpy()
        ctx.task_ids, ctx.suites, ctx.simulator = task_ids, suites, simulator
        ctx.prefixes = []
        ctx.baseline = []
        ctx.models = []
        outputs = []
        for sample, (action, task_id, state, suite) in enumerate(zip(ctx.actions, task_ids, states, suites, strict=True)):
            if model_xmls is not None:
                simulator.ensure_model(task_id, suite, model_xmls[sample])
            result, prefixes = simulator.trajectory(task_id, state, action, suite, checkpoints=True)
            outputs.append(result)
            ctx.prefixes.append(prefixes)
            ctx.baseline.append(result)
            ctx.models.append(simulator.model_sources.get((suite, task_id), simulator.env(task_id, suite).sim.model.get_xml()))
        return torch.tensor(np.stack(outputs), dtype=actions.dtype)

    @staticmethod
    def backward(ctx, gradient):
        """출력 기울기를 직렬 또는 병렬 중앙 차분 VJP로 변환해 행동 기울기를 반환한다."""
        simulator = ctx.simulator
        output_gradient = gradient.detach().cpu().double().numpy()
        requests = [(tuple(simulator.task_suites), simulator.epsilon, ctx.task_ids[sample], ctx.suites[sample],
                     ctx.actions[sample], ctx.prefixes[sample], output_gradient[sample], ctx.baseline[sample], ctx.models[sample])
                    for sample in range(len(ctx.actions))]
        if simulator.pool is None:
            action_gradient = np.stack([_trajectory_vjp(simulator, request) for request in requests])
        else:
            results = list(simulator.pool.map(_physics_vjp_worker, requests))
            action_gradient = np.stack([result[0] for result in results])
            simulator.rollout_count += sum(result[1] for result in results)
        return torch.tensor(action_gradient, dtype=gradient.dtype), None, None, None, None, None


def _trajectory_vjp(simulator, request):
    """행동을 하나씩 ±epsilon만큼 바꿔 이후 궤적의 손실 변화를 계산한다.

    VJP는 출력 기울기와 궤적 변화량의 내적으로 구하므로 전체 야코비안을 저장하지 않는다.
    앞선 행동의 변화가 이후 여러 시점에 주는 영향도 함께 반영한다.
    """
    _, epsilon, task_id, suite, actions, prefixes, gradient, _, xml = request
    simulator.ensure_model(task_id, suite, xml)
    result = np.zeros_like(actions)
    active = np.flatnonzero(np.any(gradient != 0, axis=1))
    if not len(active):
        return result
    # 손실에 기여하는 마지막 출력 시점까지만 다시 실행하면 된다.
    horizon = int(active[-1]) + 1
    for timestep in range(horizon):
        prefix = prefixes[timestep]
        for coordinate in range(7):
            # 현재 행동 하나만 바꾸되, 영향이 남는 이후 행동들은 끝까지 재실행한다.
            plus_actions, minus_actions = actions[timestep:horizon].copy(), actions[timestep:horizon].copy()
            plus_actions[0, coordinate] += epsilon
            minus_actions[0, coordinate] -= epsilon
            # Panda 그리퍼는 명령의 부호만 사용한다. 두 섭동의 부호가 같으면
            # 실제 동작도 같아 이 좌표의 국소 기울기는 0이다.
            if coordinate == 6 and np.sign(plus_actions[0, 6]) == np.sign(minus_actions[0, 6]):
                continue
            plus = simulator.trajectory(task_id, prefix["state"], plus_actions, suite, snapshot=prefix)
            minus = simulator.trajectory(task_id, prefix["state"], minus_actions, suite, snapshot=prefix)
            # VJP = 출력 기울기와 (plus-minus)/(2*epsilon)의 내적.
            result[timestep, coordinate] = np.sum(gradient[timestep:horizon] * (plus - minus)) / (2 * epsilon)
    return result


_WORKER_SIMULATORS = {}


def _physics_vjp_worker(request):
    """부모와 같은 궤적을 재현하는지 먼저 확인한 뒤, 작업 프로세스에서 VJP를 구한다."""
    suites, epsilon, task_id, suite, actions, prefixes, _, expected, xml = request
    key = (suites, epsilon)
    if key not in _WORKER_SIMULATORS:
        _WORKER_SIMULATORS[key] = ConstraintSimulator(suites, epsilon=epsilon)
    simulator = _WORKER_SIMULATORS[key]
    simulator.ensure_model(task_id, suite, xml)
    before = simulator.rollout_count
    replay = simulator.trajectory(task_id, prefixes[0]["state"], actions, suite, snapshot=prefixes[0])
    # 원래 궤적부터 다르면 그 상태에서 얻은 기울기도 신뢰할 수 없으므로 중단한다.
    if np.max(np.abs(replay - expected)) > 1e-7:
        raise RuntimeError(f"Physics worker did not reproduce the parent trajectory: {np.max(np.abs(replay - expected))}")
    result = _trajectory_vjp(simulator, request)
    return result, simulator.rollout_count - before


def trajectory_loss(predictions, joint_target, eef_target, joint_scale=0.005, eef_scale=0.001, mask=None):
    """관절각·손끝 위치의 평균 제곱 오차를 계산하고 기준 크기의 제곱으로 나눈다.

    관절 단위는 rad, 손끝 위치 단위는 m이며 mask가 있으면 실제 행동만 평균에 넣는다.
    반환값은 정규화된 두 손실과, 사람이 해석하기 쉬운 원래 단위의 RMSE이다.
    """
    joint_error = (predictions[..., :7] - joint_target).square()
    eef_error = (predictions[..., 7:] - eef_target).square()
    if mask is None:
        joint_mse, eef_mse = joint_error.mean(), eef_error.mean()
    else:
        valid = mask[..., None].to(joint_error.dtype)
        count = valid.sum().clamp_min(1)
        joint_mse = (joint_error * valid).sum() / (count * 7)
        eef_mse = (eef_error * valid).sum() / (count * 3)
    # rad와 m는 숫자 크기가 달라 기준 길이의 제곱으로 나누어 손실 크기를 조절한다.
    # 기본 기준은 관절 0.005 rad, 손끝 0.001 m이다.
    return joint_mse / joint_scale ** 2, eef_mse / eef_scale ** 2, {
        "joint_rmse_rad": float(joint_mse.detach().sqrt()),
        "eef_rmse_m": float(eef_mse.detach().sqrt()),
    }
