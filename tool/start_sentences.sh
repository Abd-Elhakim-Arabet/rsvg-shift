#!/bin/bash
# (Re)start the sentence writer (scripts/sentences.py) in the background; it watches for tiles marked done.
cd "$(dirname "$0")/.."
[ -f data/logs/sentences.pid ] && kill "$(cat data/logs/sentences.pid)" 2>/dev/null && sleep 5
setsid nohup .venv-sam3/bin/python -W ignore scripts/sentences.py run --watch "$@" >> data/logs/sentences.log 2>&1 < /dev/null &
echo $! > data/logs/sentences.pid
echo "sentence writer running (pid $!), log: data/logs/sentences.log"
