#!/usr/bin/env bash
# ZAXIRA. Ikki baza va model fayllarini bitta papkaga oladi, keyin nusxani sinab TIKLAB ko'radi.
#   deploy/backup.sh                                     yangi zaxira
#   deploy/backup.sh restore backups/2026-12-25_033000   shu nusxaga qaytish (hozirgi ma'lumot almashtiriladi!)
set -euo pipefail                                  # biror buyruq xato bersa, darrov to'xta
cd "$(dirname "$0")/.."                            # qayerdan chaqirilsa ham, loyiha papkasida ishlaymiz

if [ -n "${K8S:-}" ]; then                         # K8S=defect deploy/backup.sh: Kubernetes'dagi tizim bilan
  db() { kubectl -n "$K8S" exec -i db-0 -- "$@"; }
  files() { kubectl -n "$K8S" exec -i deploy/mlflow -- tar "$@"; }
else
  db() { docker compose exec -T db "$@"; }         # buyruqni baza konteynerining ichida bajaradi
  files() { docker compose exec -T mlflow tar "$@"; }
fi

if [ "${1:-}" = restore ]; then
  from=$2
  for name in defect mlflow; do
    db pg_restore -U defect -d "$name" --clean --if-exists --single-transaction < "$from/$name.dump"
  done
  files -xzf - --no-overwrite-dir -C /mlflow < "$from/models.tar.gz"
  echo "Tiklandi: $from"
  exit
fi

to=backups/$(date +%Y-%m-%d_%H%M%S)
half=$to.chala                                     # tekshiruvdan o'tmaguncha nomi shunday turadi
mkdir -p "$half"
for name in defect mlflow; do
  db pg_dump -U defect -Fc "$name" > "$half/$name.dump"
done
files -czf - -C /mlflow . > "$half/models.tar.gz" || [ $? = 1 ]     # 1: shu lahzada yangi fayl yozildi, xato emas

# Ochilmagan zaxira zaxira emas. Arxiv bo'sh emasmi va oxirigacha o'qiladimi?
test -s "$half/models.tar.gz"
tar -tzf "$half/models.tar.gz" > /dev/null
# Baza nusxasini vaqtinchalik bazaga tiklab, shikoyatlarni sanaymiz
trap 'db dropdb -U defect --if-exists sinov' EXIT
db createdb -U defect sinov
db pg_restore -U defect -d sinov < "$half/defect.dump"
now=$(db psql -U defect -d defect -tAc "SELECT count(*) FROM complaints")
copy=$(db psql -U defect -d sinov -tAc "SELECT count(*) FROM complaints")
if [ "$copy" -lt "$now" ]; then
  echo "XATO: bazada $now ta shikoyat, nusxada $copy ta" >&2
  exit 1
fi
mv "$half" "$to"
echo "Zaxira joyida: $to, $copy ta shikoyat, $(du -sh "$to" | cut -f1)"

if [ -n "${BACKUP_S3:-}" ]; then                   # server yonib ketsa ham qolsin: boshqa joyga nusxa
  aws s3 cp --recursive "$to" "$BACKUP_S3/$(basename "$to")"
fi
find backups -maxdepth 1 -name '*.chala' -exec rm -r {} +             # yiqilgan urinishlar endi kerak emas
find backups -maxdepth 1 -name '????-??-??_??????' | sort -r | tail -n +8 | while read -r old; do
  rm -r "$old"                                     # oxirgi yettitasi qoladi
done
