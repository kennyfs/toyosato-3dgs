#!/usr/bin/env bash
# Take over a runtime that was started in the browser (Colab web), so that the CLI scripts can use it and the browser can be closed.
# Usage: COLAB_ACCOUNT=<name> [COLAB_STATE_SUFFIX=..] colab_adopt.sh NAME [ACCELERATOR]     ACCELERATOR e.g. L4: only a runtime with that hardware
# Lists the account's runtimes with the CLI's own client and saves the one that this state file does not know yet under NAME.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd); . "$here/local.env"
acct=${COLAB_ACCOUNT:?set COLAB_ACCOUNT}; export GOOGLE_APPLICATION_CREDENTIALS=$HOME/colab_${acct}/adc.json
py=$(head -1 "$(readlink -f "$(command -v colab)")" | sed 's/^#!//'); [ -x "$py" ] || { echo "python of the colab CLI not found: $py"; exit 1; }
"$py" - "$HOME/.config/colab-cli/sessions_${acct}${COLAB_STATE_SUFFIX:-}.json" "$@" <<'PY'
import sys
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.state import SessionState, StateStore
path, name, want = sys.argv[1], sys.argv[2], (sys.argv[3].upper() if len(sys.argv) > 3 else None)
state.auth_provider = AuthProvider.ADC; store = StateStore(path); known = {s.endpoint for s in store.list().values()}
if name in store.list(): sys.exit(f"{name} exists already")
val = lambda x: getattr(x, "value", x)
A = [a for a in state.client.list_assignments() if a.endpoint not in known and (want is None or str(val(a.accelerator)).upper() == want)]
print("unknown runtimes:", [(a.endpoint, val(a.accelerator)) for a in A])
if len(A) != 1: sys.exit("need exactly one")
a = A[0]; i = a.runtime_proxy_info
store.add(SessionState(name=name, token=i.token, url=i.url, endpoint=a.endpoint, token_expires_at=i.expires_at(), variant=str(val(a.variant)), accelerator=str(val(a.accelerator)), machine_shape=getattr(a.machine_shape, "name", "STANDARD")))
print("adopted", a.endpoint, "as", name)
PY
