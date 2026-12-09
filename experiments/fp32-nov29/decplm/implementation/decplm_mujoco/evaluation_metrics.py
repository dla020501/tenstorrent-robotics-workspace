"""명령을 따르는 이동과 정지 중 drift를 구분한다. 논문의 공식 성공 지표는 아니다."""
import numpy as np


def commanded_transport(displacement,world_velocity,threshold=.1):
    """실제 명령 방향으로 이동했는지 확인한다. 정지 명령의 drift는 운반이 아니다."""
    velocity=np.asarray(world_velocity)[:2];speed=np.linalg.norm(velocity)
    return bool(speed>1e-9 and np.dot(np.asarray(displacement)[:2],velocity/speed)>threshold)


def transport_context(value,stationary=False):
    """과거 raw 카운터를 보존하고 정지 명령의 drift를 운반 성공과 구분한다."""
    if not value or 'transport_events' not in value or 'commanded_transport_events' in value:return value
    command=value.get('command')
    if command is not None:stationary=all(abs(float(v))<1e-9 for v in command[:2])
    if stationary:
        return {**value,'commanded_transport_events':0,'uncommanded_displacement_events':value['transport_events'],
            'transport_counter_scope':'원본 transport_events는 방향/명령을 보지 않은 XY 이동 proxy다. 현재 웹/중간 평가는 정지 명령이므로 drift로 구분한다.'}
    return value
