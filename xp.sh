#!/usr/bin/env bash
# One experiment: ./xp.sh T1 a "description"
# Runs CV; on KEEP commits, otherwise restores trains/<T>_<v>.py from best/.
cd "$(dirname "$0")"
out=$(PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe run.py cv "$1" "$2" --desc "$3" 2>&1 | tail -1)
echo "$out"
if [[ "$out" == *": KEEP "* ]]; then
  git -c user.name=autoresearch -c user.email=autoresearch@localhost add -A >/dev/null 2>&1
  git -c user.name=autoresearch -c user.email=autoresearch@localhost commit -qm "$1_$2: $3" >/dev/null 2>&1
else
  cp "best/$1_$2.py" "trains/$1_$2.py"
fi
