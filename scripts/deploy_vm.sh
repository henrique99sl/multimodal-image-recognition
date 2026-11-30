#!/usr/bin/env bash
# Publish the app to a server over SSH, check it through the public address, and go back to the
# previous version if it does not answer. Values reach the server through stdin, never as arguments.
#
#   SITE_HOST       public name, e.g. 203-0-113-7.sslip.io     VM_SSH_KEY      private key
#   VM_KNOWN_HOSTS  line(s) of `ssh-keyscan`, checked by you   VM_USER         default: ubuntu
#   QDRANT_URL, QDRANT_READ_KEY (or QDRANT_API_KEY)
set -euo pipefail
cd "$(dirname "$0")/.."
for name in SITE_HOST VM_SSH_KEY VM_KNOWN_HOSTS QDRANT_URL; do
  [ -n "${!name:-}" ] || { echo "$name is not set" >&2; exit 2; }
done
KEY_VALUE="${QDRANT_READ_KEY:-${QDRANT_API_KEY:-}}"
[ -n "$KEY_VALUE" ] || { echo "QDRANT_READ_KEY or QDRANT_API_KEY is not set" >&2; exit 2; }
[[ "$SITE_HOST" =~ ^[a-z0-9.-]+$ ]] || { echo "SITE_HOST is not a host name" >&2; exit 2; }
[[ "${VM_USER:=ubuntu}" =~ ^[a-z_][a-z0-9_-]*$ ]] || { echo "VM_USER is not a user name" >&2; exit 2; }

umask 077
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
printf '%s\n' "$VM_SSH_KEY" > "$tmp/key"
printf '%s\n' "$VM_KNOWN_HOSTS" > "$tmp/known_hosts"
remote() {
  ssh -i "$tmp/key" -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=20 \
    -o ServerAliveInterval=30 -o UserKnownHostsFile="$tmp/known_hosts" "$VM_USER@$SITE_HOST" "$@"
}
compose='docker compose --env-file .env -f src/deploy/compose.yml'
healthy() {
  for _ in $(seq 1 "$1"); do
    curl -fsS --max-time 10 "https://$SITE_HOST/livez" 2>/dev/null | grep -q '"identify":true' && return 0
    sleep 5
  done
  return 1
}

echo "Sending the code"   # an allowlist: nothing else can be published by accident
tar -cz --exclude='__pycache__' --exclude='.*' Dockerfile requirements.txt app sql deploy \
  | remote 'set -e; cd /opt/mir; rm -rf next; mkdir next; tar -xz -C next'
printf 'SITE_HOST=%s\nQDRANT_URL=%s\nQDRANT_API_KEY=%s\n' "$SITE_HOST" "$QDRANT_URL" "$KEY_VALUE" \
  | remote 'umask 077; cat > /opt/mir/.env.next && mv /opt/mir/.env.next /opt/mir/.env'

echo "Building on the server and starting"
if remote "set -e; cd /opt/mir
  if docker image inspect mir-app:latest >/dev/null 2>&1; then docker tag mir-app:latest mir-app:previous; fi
  rm -rf old; if [ -d src ]; then mv src old; fi; mv next src
  $compose build app && $compose up -d --wait --wait-timeout 300" && healthy 36; then
  remote 'docker image prune -f >/dev/null'
  echo "Deployed and healthy"
  exit 0
fi

echo "::error::The new version does not answer; going back to the previous one"
remote "set -e; cd /opt/mir
  docker image inspect mir-app:previous >/dev/null 2>&1 && [ -d old ] || { echo 'There is no previous version'; exit 0; }
  docker tag mir-app:previous mir-app:latest; rm -rf src; mv old src
  $compose up -d --no-build --wait --wait-timeout 300"
exit 1
