"""Link pinned Hugging Face snapshots into checkpoints/ on a new installation."""

from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


def main():
    folder = Path(__file__).parent / "checkpoints"
    folder.mkdir(exist_ok=True)
    snapshots = [
        (
            "fm",
            "robotics-diffusion-transformer/RDT2-FM",
            "f803808e3f79c77bba8bb4f3326e83d04e60783a",
            ["config.json", "pytorch_model.bin", "LICENSE"],
        ),
        (
            "vlm",
            "robotics-diffusion-transformer/RDT2-VQ",
            "ec7e7f3aa4259224481c3cbd5816cc3f35354bec",
            ["config.json", "model*.safetensors*", "LICENSE"],
        ),
        (
            "processor",
            "Qwen/Qwen2.5-VL-7B-Instruct",
            "cc594898137f460bfe9f0759e9844b3ce807cfb5",
            ["*.json", "*.txt"],
        ),
    ]
    for name, repo, revision, patterns in snapshots:
        link = folder / name
        if not link.exists():
            link.symlink_to(
                snapshot_download(repo, revision=revision, allow_patterns=patterns), target_is_directory=True
            )
    link = folder / "normalizer.pt"
    if not link.exists():
        link.symlink_to(
            hf_hub_download(
                "robotics-diffusion-transformer/RVQActionTokenizer",
                "umi_normalizer_wo_downsample_indentity_rot.pt",
                revision="a6a614ae049cc3b9fa6bd4f5fadaeee3375d4dec",
            )
        )


if __name__ == "__main__":
    main()
