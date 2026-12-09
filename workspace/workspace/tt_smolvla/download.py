"""SmolVLA 가중치와 선택한 LIBERO 데이터셋을 /data에 내려받는다.

다운로드 시점의 revision(저장소 커밋)을 고정하고 provenance.json에 기록해,
다음 실행에서도 어느 버전의 자료를 사용했는지 확인할 수 있게 한다.
"""
import argparse
import json

from huggingface_hub import HfApi, snapshot_download

from .runtime import DATA


def main():
    """선택한 데이터와 모델 파일을 받고 사용한 저장소 revision을 함께 기록한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="+", default=["libero_spatial"],
                        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    args = parser.parse_args()
    api = HfApi()
    provenance = {}
    repo = "yifengzhu-hf/LIBERO-datasets"
    # 최신 버전을 가리키는 이름 대신 구체적인 커밋 해시를 다운로드 인자로 사용한다.
    revision = api.dataset_info(repo).sha
    snapshot_download(repo, repo_type="dataset", revision=revision,
                      local_dir=DATA / "libero", allow_patterns=[f"{suite}/*" for suite in args.suites],
                      max_workers=4)
    provenance["dataset"] = {"repo_id": repo, "revision": revision, "suites": args.suites}
    repo = "lerobot/smolvla_base"
    revision = api.model_info(repo).sha
    snapshot_download(repo, revision=revision, local_dir=DATA / "models/smolvla_base",
                      allow_patterns=["*.json", "*.safetensors"], max_workers=3)
    provenance["initial_policy"] = {"repo_id": repo, "revision": revision}
    # VLM의 실제 가중치는 SmolVLA 체크포인트에 있다. 여기서는 설정과 토크나이저만 받는다.
    repo = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    revision = api.model_info(repo).sha
    snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", "*.model"], max_workers=3)
    provenance["vlm_metadata"] = {"repo_id": repo, "revision": revision}
    (DATA / "libero/provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
