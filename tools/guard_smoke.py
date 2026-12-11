#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""guard_smoke.py — F-424/t2523: prova, ANTES do deploy, que o guard do cofre sobe ativo.

O F-422 (t2522) mostrou a classe de defeito: o guard do cofre degradava em silencio no host
(o `os.open` do arquivo de dono tomava `EACCES`) e a protecao F-238 ficava inativa **so' no
lugar onde ela existe** — o journal tinha um WARNING que ninguem le'. O codigo foi consertado,
mas nada impedia a regressao: o `-m fast` roda em `tmp_path`, onde tudo e' gravavel.

Este smoke fecha esse buraco rodando a MESMA subida do guard contra um cofre TEMPORARIO, na
mesma arvore e no mesmo interpretador do deploy:

  1. carrega a config real com o parser real (`config.load`) e pergunta a ela se **exige**
     cofre (`handoff_source_dir`/`handoff_target_dir`/`vault.cold.dir` configurados);
  2. se exige, reescreve a config trocando esses diretorios por um `mkdtemp` (o cofre de
     producao pode estar travado pelo pool que esta' no ar — nunca tocamos nele) e sobe o
     guard de verdade (`vault_guard.acquire`);
  3. imprime a linha de boot (`vault_guard.boot_line`): `guard: ativo (N dirs)` ou
     `guard: inativo (motivo)`.

Rc: 0 ativo (ou config sem cofre — nada a proteger) · 10 `guard: inativo` numa config que
exige cofre · 12 nao consegui rodar (config/arvore invalida) · 2 uso.

Quem consome: `tools/predeploy_gate.py` (portao de pre-deploy) e o operador, que pode rodar
a mao para diagnosticar (`python tools/guard_smoke.py --config deploy/<cfg>.yaml`).

O que NAO faz: deploy, restart, rede, git; nao toca em `/kvslots` de producao, nao escreve
config, nao le segredo. O cofre temporario e' apagado no fim.

Uso (do diretorio `containers/pool-proxy/`):

    python tools/guard_smoke.py                    # config viva apontada pelo repo
    python tools/guard_smoke.py --config deploy/config-t2318-combined.yaml
    python tools/guard_smoke.py --json             # 1 linha, schema guard-smoke/1
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

POOL = Path(__file__).resolve().parents[1]
if str(POOL) not in sys.path:                       # roda pelo CLI, fora do pacote instalado
    sys.path.insert(0, str(POOL))

#: Config do repositorio que o control-host usa como referencia da viva (t2503/t2318). O drop-in da
#: unit aponta para a copia dela em `/opt/pool-proxy/deploy/`; aqui vale a do repo.
CONFIG_PADRAO = "deploy/config-t2318-combined.yaml"


def _remap(raw: dict, tmp: Path) -> list[str]:
    """Troca, NA CARGA, os diretorios do cofre da config pelos de um cofre temporario.

    Devolve os caminhos remapeados (o que o smoke realmente travou). Sem isso o smoke
    tentaria travar `/kvslots/handoff` do host — que em producao ja' e' do pool no ar
    (conflito legitimo, nao regressao) e, num host sem cofre, daria `inativo` por ambiente.
    """
    settings = raw.setdefault("settings", {}) or {}
    tmp = Path(tmp)
    trocados: list[str] = []
    for campo in ("handoff_source_dir", "handoff_target_dir"):
        if str(settings.get(campo) or "").strip():
            # O MESMO diretorio para os dois campos (como na config viva): o guard deduplica
            # por caminho resolvido e o smoke trava UM cofre, nao dois.
            settings[campo] = str(tmp)
            trocados.append(campo)
    # `vault.cold.dir` e' o segundo namespace de estado que o guard trava (F-399/t2518).
    # So' conta com a flag ligada — desligado o pool nunca toca nesse caminho. t2741: a
    # cascata trava UM namespace por nivel (`tiers[].dir`), e todos tem de ser remapeados:
    # o smoke NUNCA toca diretorio real (o gate roda em qualquer host, com ou sem o mount).
    cold = (((settings.get("units") or {}).get("scheduler") or {})
            .get("vault") or {}).get("cold") or {}
    tiers = [t for t in (cold.get("tiers") or []) if isinstance(t, dict)]
    if cold.get("enabled"):
        for i, tier in enumerate(tiers):
            if str(tier.get("dir") or "").strip():
                tier["dir"] = str(tmp / ("cold%d" % i))
                trocados.append("units.scheduler.vault.cold.tiers[%d].dir" % i)
        if str(cold.get("dir") or "").strip():
            # com `tiers` declarado o `dir` do bloco e' DERIVADO do nivel 0 (a validacao
            # recusa divergencia): o remapeamento acompanha o mesmo destino.
            cold["dir"] = str(tmp / ("cold0" if tiers else "cold"))
            trocados.append("units.scheduler.vault.cold.dir")
    return trocados


def smoke(config: str | Path = CONFIG_PADRAO, *, tmpdir: str | None = None) -> dict:
    """Sobe o guard contra um cofre temporario e devolve o veredito (puro o bastante p/ teste).

    `{required, state, line, ok, dirs, remapped, error}`. `ok` e' `True` quando a config nao
    exige cofre (nada a travar) OU quando todos os diretorios temporarios foram travados.
    """
    import yaml                                  # dependencia do pool (config.load usa)

    from pool_proxy import config as cfgmod
    from pool_proxy import vault_guard

    caminho = Path(config)
    # O smoke e' um processo de vida curta (o portao o roda em SUBPROCESSO): zera o estado
    # global antes de subir, senao a linha `guard: ativo (N dirs)` contaria os diretorios de
    # uma execucao anterior (que ja' foram apagados). Chamar isto de dentro do processo do
    # pool — que tem um guard vivo — NAO e' suportado: e' ferramenta de CLI/teste.
    vault_guard.reset()
    real = cfgmod.load(str(caminho))             # parser real, chave desconhecida reprova
    requer = bool(vault_guard.configured_dirs(real))
    with tempfile.TemporaryDirectory(prefix="guard-smoke-", dir=tmpdir) as tmp:
        bruto = yaml.safe_load(caminho.read_text(encoding="utf-8")) or {}
        remapeados = _remap(bruto, Path(tmp))
        alvo = Path(tmp) / "config.yaml"
        alvo.write_text(yaml.safe_dump(bruto, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
        cfg = cfgmod.load(str(alvo))
        guard = vault_guard.acquire(cfg)
        try:
            estado = vault_guard.status()
        finally:
            guard.close()
        # O cofre de producao NUNCA e' tocado: todo diretorio que o guard tentou tem de estar
        # sob o temporario (um remap incompleto aqui seria pior que nao ter smoke).
        fora = [d["dir"] for d in estado.get("dirs") or ()
                if not str(d["dir"]).startswith(str(Path(tmp).resolve()))]
        if fora:                                  # pragma: no cover - guarda de seguranca
            return {"required": requer, "state": "inativo", "ok": False,
                    "line": f"guard: inativo (smoke tocou diretorio real: {fora})",
                    "dirs": [], "remapped": remapeados, "error": "smoke fora do tmp"}
        ativo = estado["state"] == "ativo"
        return {"required": requer, "state": estado["state"], "ok": ativo or not requer,
                "line": vault_guard.boot_line(estado),
                "dirs": [d["dir"] for d in estado.get("dirs") or ()],
                "remapped": remapeados, "error": ""}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="smoke do guard do cofre (F-424/t2523)")
    ap.add_argument("--config", default=str(POOL / CONFIG_PADRAO),
                    help=f"config a validar (default: {CONFIG_PADRAO})")
    ap.add_argument("--json", action="store_true", help="1 linha, schema guard-smoke/1")
    a = ap.parse_args(argv)
    try:
        res = smoke(a.config)
    except Exception as exc:                     # noqa: BLE001 - CLI: rc, nao traceback
        print(f"guard_smoke: nao rodei ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 12
    if a.json:
        print(json.dumps({"schema": "guard-smoke/1", "config": str(a.config), **res},
                         ensure_ascii=False))
    else:
        print(res["line"])
        if not res["required"]:
            print("config sem cofre: nada a travar (guard inativo e' o esperado)")
    return 0 if res["ok"] else 10


if __name__ == "__main__":                       # pragma: no cover - entrada do CLI
    raise SystemExit(main())
