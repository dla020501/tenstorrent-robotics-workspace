"""원본 구성과 구분된 명시적 constellation 추가 학습 환경."""
from .env import MuJoCoVectorEnv,CONTROL_DT
from .constellation import extra_rewards,reward_spec


def environment_for_profile(profile):
    common={'base_reward_revision':'base-xy-zero-initial-angular-history-v2',
            'full_source_reward_equivalence_verified':False}
    if profile=='finetune':return MuJoCoVectorEnv,{'profile':profile,'paper_equivalence_verified':False,**common}
    if profile=='finetune_plus_configured_constellation':return ConstellationMuJoCoEnv,{**reward_spec(),**common}
    raise ValueError(f'알 수 없는 보상 프로필: {profile}')


class ConstellationMuJoCoEnv(MuJoCoVectorEnv):
    def rewards(self,processed):
        reward,terms=super().rewards(processed)
        extra=extra_rewards(self)*CONTROL_DT
        terms.update(constellation_contact=float(extra[...,0].mean()),
                     constellation_base_velocity=float(extra[...,1].mean()))
        return reward+extra.sum(-1).astype(reward.dtype),terms
