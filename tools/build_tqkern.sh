#!/usr/bin/env bash
# =============================================================================
# build_tqkern.sh (t2738) — passo de BUILD do kernel nativo do codec do frio.
#
# POR QUE EXISTE
# A t2735 provou que o `tqkern.c` grava os mesmos bytes do caminho puro a 139 MB/s e que o
# cofre de producao (control-host) **nao tem numpy**; sem o `.so` o codec cai no caminho puro
# (0,1 MB/s) e o `demote` de um slot de 3,3 GiB deixa de caber no `fsync`. O control-host tambem
# **nao tem compilador** (conferido em 05/12), entao o binario nao pode nascer no destino:
# ele e' compilado num host com gcc (a estacao, o `llama` ou o proprio container de build) e
# viaja no deploy com sha256. Este script e' o passo unico desse build:
#
#   bash tools/build_tqkern.sh                     # compila para lib/libtqkern.so + .sha256
#   bash tools/build_tqkern.sh --out /tmp/lib.so   # destino explicito (bancada/CI)
#   bash tools/build_tqkern.sh --host llama        # compila la' e traz o binario (Linux x86-64)
#   bash tools/build_tqkern.sh --check             # so' confere o que existe (rc 1 = atrasado)
#
# REGRAS QUE O SCRIPT FAZ CUMPRIR (todas vem de incidente ou de medida)
#   * `-ffp-contract=off -fno-fast-math` **sao obrigatorios**: FMA/contraccao muda o
#     arredondamento e portanto o byte gravado (a t2735 provou que o kernel tem de reproduzir
#     a ordem de soma do caminho puro);
#   * `-march=x86-64-v2` e' o piso de todo o parque (Haswell em diante); `v3`/AVX2 nao muda o
#     byte, so' a velocidade — se o alvo for outro, `--march` declara;
#   * o binario compilado tem de **carregar** e responder `tq_kernel_version() == 1`; se nao,
#     falha alto (um `.so` quebrado no pacote seria pior que a ausencia dele: o loader cai no
#     numpy/puro sem avisar);
#   * o sha256 fica ao lado (`libtqkern.so.sha256`) e o deploy le'/grava esse numero no
#     manifesto — binario sem procedencia nao entra;
#   * nada e' compilado em runtime no pool-proxy: este script e' o unico caminho.
#
# USO NO DEPLOY (autoridade do coordenador, nao deste script): `scripts/deploy/pool-proxy.sh
# kernel --install --from lib/libtqkern.so` empacota o binario em `/opt/pool-proxy/lib` e
# registra o sha256 no manifesto. Sem `--install` o deploy nao toca o binario.
# =============================================================================
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PKG=$(cd "$HERE/.." && pwd)
SRC="$PKG/pool_proxy/tqkern.c"
OUT="$PKG/lib/libtqkern.so"
MARCH=x86-64-v2
HOST=''
MODO=build

say() { printf '%s\n' "$*" >&2; }
die() { say "ERRO: $*"; exit 1; }

while [ $# -gt 0 ]; do
    case $1 in
        --out) OUT=${2:?--out exige caminho}; shift 2 ;;
        --march) MARCH=${2:?--march exige valor}; shift 2 ;;
        --host) HOST=${2:?--host exige destino ssh}; shift 2 ;;
        --check) MODO=check; shift ;;
        -h|--help) sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "argumento desconhecido: $1" ;;
    esac
done

[ -f "$SRC" ] || die "fonte ausente: $SRC"
SHA_FILE="$OUT.sha256"

sha_of() {
    # MSYS/Git Bash prefixa `\` no sha de arquivo aberto em modo binario: normaliza.
    local h
    if command -v sha256sum >/dev/null 2>&1; then h=$(sha256sum -- "$1")
    else h=$(shasum -a 256 -- "$1"); fi
    h=${h%% *}
    printf '%s' "${h#\\}"
}

loader_version() {  # $1 = arquivo da lib; usa o carregador REAL do pacote
    local py
    for py in "${PACKAGE_PY:-}" "$PKG/../../.venv/Scripts/python.exe" \
              "$PKG/../../.venv/bin/python" "$(command -v python3 2>/dev/null)"; do
        [ -n "$py" ] && [ -x "$py" ] || continue
        POOL_PROXY_TQ_KERNEL="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")" \
            PYTHONPATH="$PKG" "$py" - <<'EOF' 2>/dev/null && return 0
import sys
from pool_proxy import tqkern_native
lib = tqkern_native.load()
if lib is None:
    print("loader nao achou a biblioteca", file=sys.stderr)
    raise SystemExit(1)
print("tq_kernel_version=%d" % lib.tq_kernel_version())
EOF
    done
    return 1
}

if [ "$MODO" = check ]; then
    rc=0
    for f in "$OUT" "$SHA_FILE"; do
        if [ -f "$f" ]; then say "ok   $f"; else say "falta $f (rode sem --check)"; rc=1; fi
    done
    if [ -f "$OUT" ] && [ -f "$SHA_FILE" ]; then
        esperado=$(cut -d' ' -f1 <"$SHA_FILE")
        obtido=$(sha_of "$OUT")
        if [ "$esperado" = "$obtido" ]; then say "ok   sha256 confere ($obtido)"
        else say "ERRADO sha256 do .so ($obtido) != .sha256 ($esperado)"; rc=1; fi
        loader_version "$OUT" >/dev/null || { say "ERRADO o loader nao carrega $OUT"; rc=1; }
    fi
    exit "$rc"
fi

CFLAGS=(-O3 -std=c11 -fPIC -shared -ffp-contract=off -fno-fast-math -march="$MARCH"
        -Wall -Wextra)
# OpenMP e' opcional: sem `-fopenmp` o kernel roda em 1 thread (mais lento, mesmos bytes).
# `--static` no MinGW evita depender de libgomp-1.dll (o build local da estacao).
EXTRA=()
case "$(uname -s 2>/dev/null || echo desconhecido)" in
    MINGW*|MSYS*|CYGWIN*) EXTRA=(-static) ;;
    *) EXTRA=(-fopenmp) ;;
esac

mkdir -p "$(dirname "$OUT")" || die "nao criei $(dirname "$OUT")"
rm -f -- "$OUT"

compilar() {  # $1 = destino
    local out=$1
    if [ -n "$HOST" ]; then
        # build remoto: o fonte vai por stdin (nunca `bash -s` de script), volta o binario
        say "build remoto em $HOST (Linux x86-64, $MARCH)"
        ssh -o BatchMode=yes "$HOST" \
            "cc=\$(command -v gcc || command -v cc) || { echo 'sem gcc' >&2; exit 3; }"'
cd "$(mktemp -d)" || exit 4
cat > tqkern.c
"$cc" '"${CFLAGS[*]}"' '"${EXTRA[*]}"' -fopenmp tqkern.c -o libtqkern.so -lm || exit 5
cat libtqkern.so
' < "$SRC" > "$out" || return 1
    else
        local cc
        cc=$(command -v "${CC:-gcc}" 2>/dev/null || command -v cc 2>/dev/null) || {
            die "sem compilador C neste host: use --host <linux com gcc> ou rode o build no container"; }
        say "compilando $SRC -> $out ($cc, $MARCH)"
        "$cc" "${CFLAGS[@]}" "${EXTRA[@]}" "$SRC" -o "$out" -lm || return 1
    fi
    [ -s "$out" ] || return 1
}

compilar "$OUT" || die "o build falhou"
chmod 0644 "$OUT" 2>/dev/null || true

# 1) o binario responde a versao de contrato do kernel?
if versao=$(loader_version "$OUT"); then
    say "ok   carrega e responde: $versao"
else
    rm -f -- "$OUT"
    die "o .so compilado nao carrega/nao responde `tq_kernel_version()`: nao publicar assim"
fi

# 2) determinismo do proprio build (mesmo fonte + mesmas flags = mesmo binario)
tmp2=$(mktemp -d "${TMPDIR:-/tmp}/tqkern.XXXXXX") || die "mktemp"
if compilar "$tmp2/libtqkern.so" 2>/dev/null; then
    if [ "$(sha_of "$tmp2/libtqkern.so")" = "$(sha_of "$OUT")" ]; then
        say "ok   build reproduzivel (2 execucoes, mesmo sha256)"
    else
        say "AVISO build nao reproduzivel (sha256 difere entre 2 execucoes) — binario serve, mas"
        say "      o numero do manifesto muda a cada build: registre o sha do artefato, nao do build"
    fi
fi
rm -rf -- "$tmp2"

sha=$(sha_of "$OUT")
printf '%s  %s\n' "$sha" "$(basename "$OUT")" > "$SHA_FILE" || die "nao gravei $SHA_FILE"
say "ok   sha256 $sha"
say "     arquivo $OUT"
say "$sha  $OUT"
