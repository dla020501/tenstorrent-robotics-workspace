"""원본 SmolVLA 구조에 저장된 가중치를 읽고, 행동 예측 부분만 학습하도록 설정한다.

모델 구조 자체는 third_party/lerobot의 구현을 사용한다.
이 파일은 체크포인트 로딩, 입력·출력 규격 지정, VLM 동결, 가중치 해시 확인을 담당한다.
"""
import hashlib
import json
from pathlib import Path

from .runtime import DATA


def load_policy(checkpoint=None):
    """체크포인트를 CPU에 읽고 VLM을 동결한 SmolVLA 정책을 반환한다."""
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_model

    path = str(checkpoint or DATA / "models/smolvla_base")
    config = SmolVLAConfig.from_pretrained(path)
    provenance_path = DATA / "libero/provenance.json"
    if provenance_path.is_file():
        metadata = json.loads(provenance_path.read_text())["vlm_metadata"]
        if config.vlm_model_name == metadata["repo_id"]:
            snapshot = (DATA / "huggingface/hub" / ("models--" + metadata["repo_id"].replace("/", "--"))
                        / "snapshots" / metadata["revision"])
            if not snapshot.is_dir():
                raise FileNotFoundError(f"Pinned VLM metadata is unavailable: {snapshot}")
            config.vlm_model_name = str(snapshot)
    config.device = "cpu"
    config.push_to_hub = False
    config.load_vlm_weights = False  # SmolVLA 체크포인트에 VLM 가중치도 있으므로 별도로 내려받지 않는다.
    config.train_expert_only = True
    config.freeze_vision_encoder = True
    # 상태 8개 = 손끝 위치 3개 + 회전 3개 + 그리퍼 손가락 위치 2개.
    # 영상은 외부 카메라와 손목 카메라 두 장이며, 각 입력은 RGB 128×128이다.
    config.input_features = {
        "observation.state": PolicyFeature(FeatureType.STATE, (8,)),
        "observation.images.image": PolicyFeature(FeatureType.VISUAL, (3, 128, 128)),
        "observation.images.image2": PolicyFeature(FeatureType.VISUAL, (3, 128, 128)),
    }
    # 행동 7개 = 손끝 이동량 3개 + 회전 명령 3개 + 그리퍼 명령 1개.
    config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (7,))}
    # 먼저 빈 모델을 FP32로 바꾸고 가중치를 복사한다.
    # BF16 모델에 FP32 가중치를 먼저 넣으면 소수점 정보가 잘려
    # 나중에 .float()를 호출해도 학습된 값을 정확히 복원할 수 없다.
    policy = SmolVLAPolicy(config).float()
    load_model(policy, str(Path(path) / "model.safetensors"), strict=True, device="cpu")
    policy.eval()
    # VLM 모듈 전체를 명시적으로 동결하고, 학습 가능한 파라미터가 행동 관련 부분뿐인지 검사한다.
    vlm = policy.model.vlm_with_expert.vlm
    vlm.requires_grad_(False)
    vlm.eval()
    allowed = ["model.vlm_with_expert.lm_expert.", "model.state_proj.",
               "model.action_in_proj.", "model.action_out_proj.",
               "model.action_time_mlp_in.", "model.action_time_mlp_out."]
    unexpected = [name for name, parameter in policy.named_parameters()
                  if parameter.requires_grad and not any(name.startswith(prefix) for prefix in allowed)]
    if unexpected:
        raise RuntimeError(f"Parameters outside the action components are trainable: {unexpected}")
    return policy


def parameter_digest(module):
    """파라미터 이름과 실제 바이트를 SHA-256으로 묶어 가중치 동일성을 확인한다."""
    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
