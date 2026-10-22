#!/bin/sh
# PostgreSQL 공식 이미지가 빈 볼륨으로 처음 뜰 때 한 번만 실행한다 (S15P31A203-71)
# 관리자(postgres)와 BE 가 쓰는 앱 계정을 나눈다. 앱 계정은 DB 주인이라 테이블은 만들 수 있지만
# 슈퍼유저·DB 생성·계정 생성 권한은 없다 (서버 명령 실행이 되는 COPY ... PROGRAM 같은 것도 못 쓴다)
set -eu

: "${APP_DB_USER:?APP_DB_USER is required}"
: "${APP_DB_PASSWORD:?APP_DB_PASSWORD is required}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  -v app_user="$APP_DB_USER" -v app_password="$APP_DB_PASSWORD" -v db_name="$POSTGRES_DB" <<'SQL'
CREATE ROLE :"app_user" LOGIN PASSWORD :'app_password' NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
ALTER DATABASE :"db_name" OWNER TO :"app_user";
SQL
