#!/bin/sh
# Run this before making the repo public:  sh check_before_publish.sh
if grep -rn "FILL IN" --include="*.md" . ; then
  echo ""
  echo "Fix the lines above before making the repo public."
  exit 1
fi
echo "No placeholders left."
