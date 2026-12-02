#!/usr/bin/env bash
# Run a test command and fail unless its test harnesses ran at least a given
# number of tests.  A name filter that matches nothing, or a test target
# that lost its tests, otherwise passes as "test result: ok. 0 passed".
#
# Usage: ci_test_ran.sh [--min N] COMMAND [ARG]...
#
# COMMAND's standard output and error are passed through unchanged.  The
# count is the sum of the "N passed" fields of every libtest summary line
# ("test result: ok. N passed; M failed; ..."): ignored and filtered-out
# tests do not count.  N defaults to 1.
#
# Exit code: COMMAND's own when it fails; 1 when it succeeds having run
# fewer than N tests; 2 on a usage error; 0 otherwise.

set -euo pipefail

die() { echo "ci_test_ran: $*" >&2; exit 2; }

min=1
if [[ "${1:-}" == --min ]]; then
    [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || die "--min takes a non-negative integer"
    min=$2
    shift 2
fi
[[ $# -ge 1 ]] || die "usage: ci_test_ran.sh [--min N] COMMAND [ARG]..."

log=$(mktemp)
trap 'rm -f "$log"' EXIT

status=0
"$@" 2>&1 | tee "$log" || status=${PIPESTATUS[0]}
[[ $status -eq 0 ]] || exit "$status"

ran=$(sed -n 's/.*test result: .*[^0-9]\([0-9][0-9]*\) passed;.*/\1/p' "$log" |
    awk '{ n += $1 } END { print n + 0 }')
if [[ $ran -lt $min ]]; then
    echo "ci_test_ran: $* ran $ran test(s), expected at least $min" >&2
    exit 1
fi
echo "ci_test_ran: $ran test(s) passed"
