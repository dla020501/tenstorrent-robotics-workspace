"""공개 runner의 episode 시계와 로봇별 종료/timeout 규약."""
import numpy as np


def validate_initial_steps(steps,num_envs,episode_seconds,dt):
    values=np.asarray(steps)
    if values.shape!=(num_envs,) or not np.isfinite(values).all():raise ValueError('초기 episode step 배열이 잘못됐습니다.')
    maximum=round(episode_seconds/dt)
    if np.any(values!=np.floor(values)) or np.any(values<0) or np.any(values>=maximum):
        raise ValueError('초기 episode step은0 이상 최대 길이 미만의 정수여야 합니다.')
    return values.astype(np.int64)


def agent_timeouts(agent_terminated,truncated):
    """다른 로봇 실패로 함께 reset된 로봇은 원본 wrapper처럼 timeout으로 처리한다."""
    terminated=np.asarray(agent_terminated,dtype=bool);truncated=np.asarray(truncated,dtype=bool)
    if terminated.ndim!=2 or terminated.shape[1]!=2 or truncated.shape!=(len(terminated),):
        raise ValueError('로봇별 종료 배열의 크기가 다릅니다.')
    return truncated[:,None] | (terminated.any(axis=1)[:,None] & ~terminated)
