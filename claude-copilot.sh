(base) ➜  aihero cat ~/.claude/claude-copilot.sh
#!/usr/bin/env bash
# Starts copilot-api (4141) and the shim (4142, localhost only) if needed, runs claude, stops what it started.
# Proxy env vars are set here, only for this launch, so plain `claude` is unaffected.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
COPILOT_API_VERSION="0.7.0"                 # pinned; bump deliberately
RATE_LIMIT="${COPILOT_RATE_LIMIT:-1}"       # seconds between upstream requests (--wait queues instead of erroring)
started=()
up() { lsof -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }
wait_port() { for _ in $(seq 1 60); do up "$1" && return 0; sleep 0.5; done; echo "port $1 did not start" >&2; return 1; }

if ! up 4141; then
  # HOST=127.0.0.1: copilot-api passes no hostname to srvx, which falls back to $HOST (default = all interfaces)
  HOST=127.0.0.1 npx --yes "copilot-api@${COPILOT_API_VERSION}" start --rate-limit "$RATE_LIMIT" --wait >>"$DIR/proxy.log" 2>&1 &
  started+=($!)
  wait_port 4141 || exit 1
fi
if ! up 4142; then
  node "$DIR/copilot-shim.mjs" >>"$DIR/shim.log" 2>&1 &
  started+=($!)
  wait_port 4142 || exit 1
fi

cleanup() { for p in "${started[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; }
trap cleanup EXIT INT TERM

export ANTHROPIC_BASE_URL="http://127.0.0.1:4142"
export ANTHROPIC_AUTH_TOKEN="dummy"
export ANTHROPIC_MODEL="claude-sonnet-5.5"
export ANTHROPIC_DEFAULT_SONNET_MODEL="claude-sonnet-5.5"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="gpt-4.1"
export ANTHROPIC_SMALL_FAST_MODEL="gpt-4.1"
export DISABLE_NON_ESSENTIAL_MODEL_CALLS="1"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1"
claude "$@"