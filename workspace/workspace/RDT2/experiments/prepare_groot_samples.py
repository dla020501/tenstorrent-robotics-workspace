"""Run the unmodified author's recorded-frame extractor in the data environment."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import importlib.util
from pathlib import Path
from types import SimpleNamespace


def main():
    root = Path('/data/s2/minseok/rdt2-assets/reference/changh95/groot_comparison_20261117')
    assert not (root/'dataset_samples/samples.json').exists()
    spec = importlib.util.spec_from_file_location('author_agreement',root/'port/code/scripts/eval_agreement.py')
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    author.cmd_extract(SimpleNamespace(dataset_dir=str(root/'upstream/demo_data/robot_sim.PickNPlace'),
        out=str(root/'dataset_samples'),max_episodes=5,per_episode=10,seed_base=1000,
        openloop_steps=0,openloop_seed=0,extra=[],extra_name_demo=False))


if __name__ == '__main__':
    main()
