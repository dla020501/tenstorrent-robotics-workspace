"""Recompute the reported OpenVLA holdout metrics from saved, per-token predictions.

Run with Python 3.10+ and the two public JSON files:
python check_token_scores.py extended-frame-scores.json extended-metrics.json
"""
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import fmean
import json
import sys


def main(token_scores, summary):
    frames, predictions = token_scores['frames'], token_scores['heads']
    for name, scores in predictions.items():
        assert len(scores) == len(frames)
        groups = {frame['group'] for frame in frames}
        for group in sorted(groups):
            target_logp = []
            counts = Counter()
            for i, (frame, score) in enumerate(zip(frames, scores)):
                if frame['group'] != group:
                    continue
                label = frame['token_ids']
                top = score['greedy_ids']
                original = predictions['original/none'][i]['greedy_ids']
                assert len(top) == len(original) == len(label) == len(score['full_vocab_target_logp'])
                counts['correct'] += sum(a == b for a, b in zip(label, top))
                counts['changed'] += sum(a != b for a, b in zip(original, top))
                target_logp.extend(score['full_vocab_target_logp'])
            recorded = summary['results'][name][group]
            ce = -fmean(target_logp)
            assert isclose(ce, recorded['full_vocab_token_CE'],rel_tol=1e-12)
            assert counts['correct'] == recorded['teacher_forced_top1_correct']
            assert counts['changed'] == recorded['teacher_forced_top1_changed']
            assert len(target_logp) == recorded['tokens']
            if name in ('original/none', 'OpenVLA-step96/tt') and group == 'same-task':
                print(f"{name}: CE {ce:.8f}, correct {counts['correct']}/{len(target_logp)}, changed {counts['changed']}")
    print(f"Verified {len(predictions)} weight sets across {len(groups)} evaluation groups.")


if __name__ == '__main__':
    main(*(json.loads(Path(filename).read_text()) for filename in sys.argv[1:]))
