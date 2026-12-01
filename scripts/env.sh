# source scripts/env.sh  — activate the project venv without ROS's PYTHONPATH leaking in.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset PYTHONPATH
source "$_here/.venv/bin/activate"
export PYTHONPATH="$_here"
