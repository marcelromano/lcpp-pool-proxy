#!/bin/sh
# Installed root:root 0750; configuration is DATA, never shell code.
set +x
set -eu
PATH=/usr/bin:/bin
export PATH
LC_ALL=C
export LC_ALL
umask 077
[ "$#" -eq 0 ] || exit 2
# Never inherit a credential's export attribute or a caller's temporary path.
unset POOL_CLIENT_KEY key
TMPDIR=/tmp
export TMPDIR
work=
cleanup() { [ -z "$work" ] || /usr/bin/rm -rf -- "$work"; }
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
fetch_metrics() {
    config=/etc/pool-proxy.env
    # Reject symlinks, special files and writable parent directories.
    [ ! -L "$config" ] && [ -f "$config" ] || return 1
    [ "$(/usr/bin/stat -c '%u:%a' "$config")" = 0:600 ] || return 1
    parent=${config%/*}
    [ ! -L "$parent" ] || return 1
    parent_meta=$(/usr/bin/stat -c '%u:%a' "$parent") || return 1
    case "$parent_meta" in 0:*[2367]?|0:*[2367]) return 1 ;; 0:*) ;; *) return 1 ;; esac
    size=$(/usr/bin/stat -c '%s' "$config") || return 1
    [ "$size" -gt 0 ] && [ "$size" -le 16384 ] || return 1
    # od sees bytes, including NUL (shell variables cannot preserve NUL).
    /usr/bin/od -An -v -t u1 "$config" | /usr/bin/awk '
        {for(i=1;i<=NF;i++) if($i==0 || $i==13) bad=1}
        END {exit bad}' || return 1
    # Validate names only; other values remain opaque input bytes, never copied
    # into parser variables, evaluated, exported, or emitted (even on errors).
    key=$(/usr/bin/awk '
        !/^[A-Za-z_][A-Za-z0-9_]*=/ {bad=1; next}
        /^POOL_CLIENT_KEY=/ {
            count++
            if ($0 !~ /^POOL_CLIENT_KEY=[A-Za-z0-9_./+==-]+$/) bad=1
            value=substr($0,17)
        }
        END {if(bad || count!=1 || value=="") exit 1; print value}
    ' "$config") || return 1
    work=$(/usr/bin/mktemp -d /tmp/pp-metrics.XXXXXXXXXX) || return 1
    body=$work/body
    # ulimit caps actual writes even when Content-Length is absent or false.
    status=$(printf 'Authorization: Bearer %s\n' "$key" |
        (ulimit -f 256; exec /usr/bin/env -i PATH=/usr/bin:/bin /usr/bin/curl -q -fsS --max-time 3 \
        --max-filesize 262144 --noproxy '*' -H @- -o "$body" -w '%{http_code}' \
        http://127.0.0.1:8100/metrics)) || return 1
    [ "$status" = 200 ] || return 1
    size=$(/usr/bin/stat -c '%s' "$body") || return 1
    [ "$size" -gt 0 ] && [ "$size" -le 262144 ] || return 1
    /usr/bin/od -An -v -t u1 "$body" | /usr/bin/awk '
        {for(i=1;i<=NF;i++) if($i==0 || $i==13) bad=1}
        END {exit bad}' || return 1
    content=$(/usr/bin/cat "$body")
    case "$content" in *"$key"*) return 1 ;; esac
    /usr/bin/awk '
        length($0)>4096 {bad=1}
        /^# (HELP|TYPE) pool_/ {next}
        /^pool_[a-z_]+(\{.*\})? [0-9eE+.-]+$/ {n++; next}
        {bad=1}
        END {exit (bad || !n)}
    ' "$body" || return 1
    printf '%s\n' "$content"
}
fetch_metrics 2>/dev/null
