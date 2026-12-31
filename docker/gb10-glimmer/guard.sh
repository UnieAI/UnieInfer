#!/bin/bash
# Container entry point: run the server, and end this container itself when the
# host's available memory falls below 12 GB, before the machine can hang.
"$@" &
p=$!; trap 'kill -TERM $p; wait $p; exit 0' TERM INT
while sleep 1; do
  kill -0 $p 2>/dev/null || { wait $p; r=$?; echo "GUARD: server ended with $r"; exit $r; }
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ "$a" -lt 12 ] && { echo "GUARD: ${a}GB available, exiting"; exit 3; }
done
