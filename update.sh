#!/usr/bin/env sh
# Update Sports Helpers to the latest version on main, then start it with ./start.sh.
set -e
cd "$(dirname "$0")"
command -v git >/dev/null || { echo "Git is needed to update."; exit 1; }
if [ -n "$(git status --porcelain)" ]; then
  echo "You have local changes in this folder. Commit or stash them first, then run ./update.sh again."
  git status --short
  exit 1
fi
echo "Fetching the latest version ..."
git fetch origin main
git checkout main
git pull --ff-only origin main
echo
echo "Updated. Now on:"
git log -1 --format="  %h %cd  %s" --date=short
echo "Start the app with ./start.sh."
