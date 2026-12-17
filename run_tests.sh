#!/bin/sh
# Run the locked suite. Verify the locks first: a passing suite means nothing
# if the tests were edited to make it pass.
cd "$(dirname "$0")" || exit 1
python3 tools/verify_locks.py
status=$?
if [ "$status" != "0" ] && [ "$status" != "2" ]; then
  echo "refusing to run: locked tests have been modified." >&2
  exit 1
fi
echo
exec python3 -m unittest discover -s tests -t . "$@"
