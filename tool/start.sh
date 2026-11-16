#!/bin/bash
# (Re)start the review tool in the background; PID kept in data/logs/tool.pid.
cd "$(dirname "$0")/.."
[ -f data/logs/tool.pid ] && kill "$(cat data/logs/tool.pid)" 2>/dev/null && sleep 2
EXTRA=()
if [ -f data/logs/tool_auth ]; then
  export TOOL_AUTH="$(cat data/logs/tool_auth)"   # user:password for network access (not in git)
  [ -f data/logs/tool_auth_main ] && export TOOL_AUTH_MAIN="$(cat data/logs/tool_auth_main)"   # main reviewer's login
  EXTRA=(--second-port 8766)                       # second annotator's own port (his Tailscale link proxies here)
fi
setsid nohup .venv/bin/python -W ignore tool/server.py "${EXTRA[@]}" "$@" > data/logs/tool.log 2>&1 < /dev/null &
echo $! > data/logs/tool.pid
echo "review tool: http://127.0.0.1:8765 (pid $!)"
