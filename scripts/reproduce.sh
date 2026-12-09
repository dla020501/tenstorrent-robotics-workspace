#!/usr/bin/env bash
# Run from any directory. Each simulator has a separate, pinned Python environment.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
    cat <<'HELP'
Usage: scripts/reproduce.sh CASE [options]
  videos                    Verify all 16 README videos.
  {mapush,decplm}-scores    Recompute outcomes from the recorded physics episodes.
  changh95-check             Compare saved actions with the pinned changh95 references.
  devices                   List Linux device nodes and negotiated PCIe links.
  gradients-{cpu,native,port}   Recompute seven VLA layer gradients (--model selects one).
  pi0-{cpu,native,port,cpu-after-native,cpu-after-port}
  octo-{cpu,port}           Replay recorded actions in LIBERO.
  pusht-{cpu,port}          Run PushT with new policy actions (two CPU SGD steps).
  pusht-replay-{cpu,port}   Replay the published PushT actions.
  act-release               Run the released ACT policy on CPU.
  act-replay-{release,cpu,tt}
                            Replay the original CPU evaluator's actions in ALOHA.
  flow-{42,43}-{cpu,port}   Replay Adroit Hammer physics from its recorded actions.
Options are passed through to the case script. Use --out DIR for a new run directory.
HELP
    exit 0
fi
name=$1
shift
cd "$root"
case "$name" in
    videos) exec "${PYTHON:-python3}" scripts/verify_videos.py "$@";;
    devices) exec "${PYTHON:-python3}" scripts/tt_devices.py "$@";;
    mapush-scores) exec "${PYTHON:-python3}" scripts/marl_scores.py mapush "$@";;
    changh95-check)
        group=scores; version=3.12; venv=${SCORES_VENV:-"$root/.venv-scores"}
        args=(scripts/check_changh95.py);;
    decplm-scores)
        group=scores; version=3.12; venv=${SCORES_VENV:-"$root/.venv-scores"}
        args=(scripts/marl_scores.py decplm);;
    gradients-cpu)
        group=policy; version=3.12; venv=${POLICY_VENV:-"$root/.venv-policy"}
        args=(scripts/vla_gradients.py cpu);;
    gradients-native|gradients-port)
        group=tt; version=3.12; venv=${TT_VENV:-"$root/.venv-tt"}
        args=(scripts/vla_gradients.py "${name##*-}");;
    pi0-cpu|pi0-native|pi0-port|pi0-cpu-after-native|pi0-cpu-after-port|octo-cpu|octo-port)
        group=libero; version=3.10; venv=${LIBERO_VENV:-"$root/.venv-libero"}
        args=(scripts/libero_replay.py "$name");;
    pusht-cpu|pusht-port|pusht-replay-cpu|pusht-replay-port)
        group=policy; version=3.12; venv=${POLICY_VENV:-"$root/.venv-policy"}
        mode=policy
        if [[ $name == pusht-replay-* ]]; then mode=replay; fi
        args=(scripts/pusht.py "$mode" --arm "${name##*-}");;
    act-release|act-replay-release|act-replay-cpu|act-replay-tt)
        group=policy; version=3.12; venv=${POLICY_VENV:-"$root/.venv-policy"}
        mode=replay
        if [[ $name == act-release ]]; then mode=policy; fi
        args=(scripts/act_aloha.py "$mode" --arm "${name##*-}");;
    flow-42-cpu|flow-42-port|flow-43-cpu|flow-43-port)
        group=flow; version=3.10; venv=${FLOW_VENV:-"$root/.venv-flow"}
        seed=${name#flow-}; seed=${seed%-*}
        args=(--seed "$seed" --arm "${name##*-}");;
    *) echo "Unknown case: $name (see --help)" >&2; exit 2;;
esac
if [[ ! -x "$venv/bin/python" || ! -f "$venv/.robotics-setup-complete" ]]; then
    if [[ -z ${PYTHON:-} ]]; then
        if command -v "python$version" >/dev/null; then
            PYTHON=$(command -v "python$version")
        elif command -v uv >/dev/null; then
            PYTHON=$(uv python find "$version") || { echo "Install Python $version with uv python install $version" >&2; exit 2; }
        else
            echo "Install Python $version or set PYTHON to its executable." >&2; exit 2
        fi
    fi
    export PYTHON
    bash "$root/scripts/setup-$group.sh"
fi
if [[ $group == flow ]]; then exec "$root/scripts/flow-replay.sh" "${args[@]}" "$@"; fi
exec "$venv/bin/python" "${args[@]}" "$@"
