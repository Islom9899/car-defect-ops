#!/usr/bin/env bash
# BACKUP. Saves the two databases and the model files into one folder, then RESTORES the copy as a test.
#   deploy/backup.sh                                     new backup
#   deploy/backup.sh restore backups/2026-12-25_033000   go back to this copy (replaces the present data!)
set -euo pipefail                                  # stop at the first command that fails
cd "$(dirname "$0")/.."                            # always work in the project folder

if [ -n "${K8S:-}" ]; then                         # K8S=defect deploy/backup.sh: for the system in Kubernetes
  db() { kubectl -n "$K8S" exec -i db-0 -- "$@"; }
  files() { kubectl -n "$K8S" exec -i deploy/mlflow -- tar "$@"; }
else
  db() { docker compose exec -T db "$@"; }         # runs a command inside the database container
  files() { docker compose exec -T mlflow tar "$@"; }
fi

if [ "${1:-}" = restore ]; then
  from=$2
  for name in defect mlflow; do
    db pg_restore -U defect -d "$name" --clean --if-exists --single-transaction < "$from/$name.dump"
  done
  files -xzf - --no-overwrite-dir -C /mlflow < "$from/models.tar.gz"
  echo "Restored: $from"
  exit
fi

to=backups/$(date +%Y-%m-%d_%H%M%S)
half=$to.partial                                     # keeps this name until it has passed the check
mkdir -p "$half"
for name in defect mlflow; do
  db pg_dump -U defect -Fc "$name" > "$half/$name.dump"
done
files -czf - -C /mlflow . > "$half/models.tar.gz" || [ $? = 1 ]     # 1: a file changed at that moment, not an error

# A backup that was never opened is not a backup. Is the archive complete and readable to its end?
test -s "$half/models.tar.gz"
tar -tzf "$half/models.tar.gz" > /dev/null
# Restore the database copy into a temporary database and count the complaints
trap 'db dropdb -U defect --if-exists backup_test' EXIT
db createdb -U defect backup_test
db pg_restore -U defect -d backup_test < "$half/defect.dump"
now=$(db psql -U defect -d defect -tAc "SELECT count(*) FROM complaints")
copy=$(db psql -U defect -d backup_test -tAc "SELECT count(*) FROM complaints")
if [ "$copy" -lt "$now" ]; then
  echo "ERROR: $now complaints in the database, $copy in the copy" >&2
  exit 1
fi
mv "$half" "$to"
echo "Backup done: $to, $copy complaints, $(du -sh "$to" | cut -f1)"

if [ -n "${BACKUP_S3:-}" ]; then                   # a second copy elsewhere, in case the server is lost
  aws s3 cp --recursive "$to" "$BACKUP_S3/$(basename "$to")"
fi
find backups -maxdepth 1 -name '*.partial' -exec rm -r {} +             # failed attempts are not needed any more
find backups -maxdepth 1 -name '????-??-??_??????' | sort -r | tail -n +8 | while read -r old; do
  rm -r "$old"                                     # the last seven stay
done
