#!/bin/bash
# Camera-ready motion metrics (wraps paper/eval_motion.sh with the camera-ready env settings).
#   bash scripts/fencing/camera_ready/eval_motion.sh ours|flat <checkpoint> <tag>
M="${1:?ours|flat}"; C="${2:?ckpt}"; T="${3:?tag}"
X=(+env.game_state_fresh=True)
[[ "$M" == flat ]] && X+=(+env.win_frame_hit=2 +env.bout_rules=True +env.bout_reward=original)
bash scripts/fencing/paper/eval_motion.sh "$M" "$C" "$T" "${X[@]}" "${@:4}"
