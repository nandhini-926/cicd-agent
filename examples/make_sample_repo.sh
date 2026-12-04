#!/usr/bin/env sh
# Creates a local git repo from examples/sample_app with version v1 tagged, as the Coding,
# Testing and Security agents would leave it. Usage: ./make_sample_repo.sh /tmp/proj_123_repo
set -e
DEST="${1:-/tmp/proj_123_repo}"
SRC="$(cd "$(dirname "$0")/sample_app" && pwd)"
rm -rf "$DEST" && mkdir -p "$DEST" && cp -r "$SRC"/. "$DEST"/
cd "$DEST"
: > requirements.txt
echo v1 > VERSION
cat > reports/security_report.json <<'EOF'
{"version": "v1", "agent": "security", "findings": [{"severity": "low", "title": "Server header discloses Python version"}]}
EOF
cat > reports/test_report.json <<'EOF'
{"version": "v1", "agent": "testing", "passed": 3, "failed": 0, "coverage": 92.0}
EOF
git init -q -b main
git -c user.name=coding-agent -c user.email=coding@platform.local add -A
git -c user.name=coding-agent -c user.email=coding@platform.local commit -qm "coding agent: v1"
git tag v1
echo "local repo ready at $DEST (tag v1)"
