"""t2786 — dependencia do codec do cofre frio declarada, verificada e publicada.

O que esta suite tranca (a cadeia que fecha o no-op mudo da t2785 §2.4/§3):

* **declaracao** — `numpy` (o backend portavel do codec) esta' em `requirements.txt`, e a doc
  do caminho rapido (kernel nativo) existe e e' a que o deploy/`/stats` citam;
* **veredito** (`codec_backend.check`) — quatro estados honestos: sem bloco `vault.cold`,
  nenhuma chave ligada, chave ligada com a flag off (inerte) e chave ligada sem backend;
  `ok` e' a verdade do HOST e `enforced` e' a politica (env), nunca a mesma coisa;
* **subida** — `cli.main` **recusa** (rc 4) uma config que liga `codec_recurrent: bf16` num
  host sem backend; `POOL_CODEC_PREFLIGHT=0` sobe e publica `enforced: false`/`ok: false`;
  a config viva do deploy (nenhuma chave) sobe normalmente;
* **encode** — sem backend a recusa tem classe propria (`CodecNoBackend`, subclasse de
  `CodecRefused`) e acontece ANTES de escrever o envelope (o cofre cai na copia crua e conta
  `codec_no_backend`, teste de ponta a ponta no `test_t2759_cold_bf16`);
* **`/stats`** — a forma do nulo e a do plugin ganham `codec_backend`/`codec_no_backend` (o
  painel le' `ok: false` em vez de `codec_recurrent: bf16` mentindo);
* **portao** — `tools/codec_smoke.py` exercita a conversao real e `predeploy_gate` traduz
  "chave ligada sem backend" em rc 10 (VERMELHO antes do restart);
* **custo zero com a flag off** — importar `pool_proxy.codec_backend` num processo limpo nao
  importa numpy nem o plugin do cofre (a sondagem e' tardia, dentro de `probe`).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pool_proxy import codec_backend                                   # noqa: E402
from pool_proxy.config.schema import VaultColdCfg                      # noqa: E402

#: Tudo o que este teste le' esta' DENTRO do pacote (`containers/pool-proxy/`): o export do
#: repo publico nao precisa excluir este arquivo (`tests/test_t2514_exclude_files.py` varre o
#: sinal de "le fora do pacote" — aqui nao ha' nenhum).
POOL = Path(__file__).resolve().parents[1]
DEPLOY = POOL / "deploy"
LIVE = DEPLOY / "config-t2318-combined.yaml"


def _sem_backend(monkeypatch):
    """Host do control-host antes da dependencia: nem `libtqkern`, nem numpy."""
    monkeypatch.setattr(codec_backend, "probe", lambda **kw: {
        "native": False, "native_path": "", "native_error": "teste: sem .so",
        "numpy": False, "numpy_version": "", "numpy_error": "teste: sem numpy",
        "best": "none"})
    monkeypatch.setattr(codec_backend, "_CACHE", {})


def _com_backend(monkeypatch, *, backend: str = "numpy"):
    info = {"native": backend == "native", "native_path": "/opt/pool-proxy/lib/libtqkern.so"
            if backend == "native" else "",
            "native_error": "", "numpy": backend == "numpy",
            "numpy_version": "2.5.5" if backend == "numpy" else "", "numpy_error": "",
            "best": backend}
    monkeypatch.setattr(codec_backend, "probe", lambda **kw: dict(info))
    monkeypatch.setattr(codec_backend, "_CACHE", {})


def _cold(**over) -> VaultColdCfg:
    base = {"enabled": True, "dir": "/kvslots-cold-ssd/vault", "cap_bytes": 1024}
    base.update(over)
    return VaultColdCfg(**base)


# ---------------------------------------------------------------------------
# 1) declaracao: a dependencia esta' escrita onde o deploy le'
# ---------------------------------------------------------------------------


def test_requirements_declara_o_backend_do_codec():
    """t2786: sem `numpy` declarado, uma chave de codec ligada nao tem como funcionar.

    O teste existe para o dia em que alguem "limpar" o `requirements.txt` sem olhar o codec:
    o kernel nativo continua sendo o caminho rapido, mas ele **nao** e' instalavel por wheel
    (o control-host nao tem compilador), entao numpy e' a dependencia portavel que sobra.
    """
    texto = (POOL / "requirements.txt").read_text(encoding="utf-8")
    linhas = [ln.split("#", 1)[0].strip() for ln in texto.splitlines()]
    assert any(ln.lower().startswith("numpy") for ln in linhas), \
        "requirements.txt perdeu o numpy (backend do codec do frio)"
    # o kernel nativo continua documentado como caminho rapido (e' o que o norte mediu)
    build = (POOL / "tools" / "build_tqkern.sh").read_text(encoding="utf-8")
    assert "libtqkern" in build
    doc = (POOL / "docs" / "codec-backend.md").read_text(encoding="utf-8")
    assert "codec_recurrent" in doc and "numpy" in doc
    # e o snippet pronto para ligar o bf16 aponta o pre-requisito (nao liga nada sozinho)
    snippet = (DEPLOY / "cold-bf16.snippet.yaml").read_text(encoding="utf-8")
    assert "codec_smoke" in snippet and "numpy" in snippet


def test_importar_o_modulo_nao_custa_numpy_nem_o_plugin():
    """A flag off tem de custar zero: a sondagem do backend e' tardia (`probe`)."""
    codigo = ("import sys; import pool_proxy.codec_backend as cb;"
              "print('numpy' in sys.modules,"
              " 'pool_proxy.vaultcold' in sys.modules,"
              " 'pool_proxy.coldcodec' in sys.modules,"
              " cb.cold_of(None))")
    proc = subprocess.run([sys.executable, "-c", codigo], cwd=str(POOL),
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["False", "False", "False", "None"]


# ---------------------------------------------------------------------------
# 2) veredito (`check`): quatro estados honestos, nunca um chute
# ---------------------------------------------------------------------------


def test_sem_bloco_vault_cold_e_desligado():
    rel = codec_backend.check(None)
    assert rel["state"] == codec_backend.STATE_OFF
    assert rel["ok"] is True and rel["backend"] is None
    assert rel["keys"] == [] and rel["missing"] == []


def test_config_viva_nao_exige_backend(monkeypatch):
    """A producao de hoje: `codec: none` + `codec_checkpoints: last` (corte de bytes)."""
    from pool_proxy import config as cfgmod
    _sem_backend(monkeypatch)                   # mesmo num host sem backend: nada a exigir
    cold = codec_backend.cold_of(cfgmod.load(str(LIVE)))
    rel = codec_backend.check(cold)
    assert rel["state"] == codec_backend.STATE_NONE
    assert rel["ok"] is True and rel["missing"] == [] and rel["keys"] == []
    # `codec_checkpoints` NAO e' chave de codec: e' `trim_checkpoints`, copia literal
    assert "codec_checkpoints" not in json.dumps(rel["keys"])
    assert codec_backend.preflight(cfgmod.load(str(LIVE)))["ok"] is True


def test_chave_ligada_com_flag_off_e_inerte(monkeypatch):
    """Chave no YAML com `enabled: false` nao exige backend: nada demove."""
    _sem_backend(monkeypatch)
    rel = codec_backend.check(_cold(enabled=False, codec_recurrent="bf16"))
    assert rel["state"] == codec_backend.STATE_OFF
    assert rel["ok"] is True
    assert rel["keys"] == [{"key": "codec_recurrent", "value": "bf16", "needs": "bf16"}]


def test_chave_ligada_sem_backend_e_falta_backend(monkeypatch):
    _sem_backend(monkeypatch)
    rel = codec_backend.check(_cold(codec_recurrent="bf16"))
    assert rel["state"] == codec_backend.STATE_MISSING
    assert rel["ok"] is False
    assert rel["backend"] == "none"
    assert rel["missing"] == ["codec_recurrent=bf16"]
    assert "kernel nativo" in rel["detail"] and "numpy" in rel["detail"]
    # o codigo de linha (`codec: tq3`) tem o mesmo requisito e a mesma recusa
    rel2 = codec_backend.check(_cold(codec="tq3"))
    assert rel2["state"] == codec_backend.STATE_MISSING
    assert rel2["missing"] == ["codec=tq3"]
    # as duas chaves juntas: uma linha so', com as duas
    rel3 = codec_backend.check(_cold(codec="tq4", codec_recurrent="bf16"))
    assert rel3["missing"] == ["codec=tq4", "codec_recurrent=bf16"]


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_chave_ligada_com_backend_e_ok(monkeypatch, backend):
    _com_backend(monkeypatch, backend=backend)
    rel = codec_backend.check(_cold(codec_recurrent="bf16"))
    assert rel["state"] == codec_backend.STATE_OK and rel["ok"] is True
    assert rel["backend"] == backend
    assert rel["missing"] == []
    assert (rel["native_path"] != "") is (backend == "native")


def test_enforced_e_politica_e_nao_muda_o_veredito(monkeypatch):
    _sem_backend(monkeypatch)
    monkeypatch.delenv(codec_backend.ENV, raising=False)
    assert codec_backend.enforced() is True
    monkeypatch.setenv(codec_backend.ENV, "0")
    assert codec_backend.enforced() is False
    rel = codec_backend.check(_cold(codec_recurrent="bf16"))
    assert rel["enforced"] is False and rel["ok"] is False       # honesto nos dois modos


# ---------------------------------------------------------------------------
# 3) preflight: a subida recusa, ou diz que nao vai recusar
# ---------------------------------------------------------------------------


def test_preflight_recusa_chave_sem_backend(monkeypatch):
    _sem_backend(monkeypatch)
    monkeypatch.delenv(codec_backend.ENV, raising=False)
    with pytest.raises(codec_backend.CodecNoBackend) as exc:
        codec_backend.preflight(_cold(codec_recurrent="bf16"))
    msg = str(exc.value)
    assert "SEM backend" in msg and "numpy" in msg and "POOL_CODEC_PREFLIGHT" in msg
    # o ultimo veredito fica publicado para o `/stats`/diagnostico
    assert codec_backend.last()["state"] == codec_backend.STATE_MISSING


def test_preflight_com_rollback_sobe_mas_avisa(monkeypatch, caplog):
    _sem_backend(monkeypatch)
    monkeypatch.setenv(codec_backend.ENV, "0")
    with caplog.at_level("ERROR", logger="pool_proxy.codec_backend"):
        rel = codec_backend.preflight(_cold(codec_recurrent="bf16"))
    assert rel["ok"] is False and rel["enforced"] is False
    assert any("subindo SEM backend" in r.message for r in caplog.records)


def test_preflight_aceita_a_config_viva_e_o_bloco_direto(monkeypatch):
    from pool_proxy import config as cfgmod
    _sem_backend(monkeypatch)
    cfg = cfgmod.load(str(LIVE))
    assert codec_backend.cold_of(cfg) is codec_backend.cold_of(codec_backend.cold_of(cfg))
    assert codec_backend.preflight(cfg)["ok"] is True


# ---------------------------------------------------------------------------
# 4) subida (`cli.main`): rc 4 com a chave ligada sem backend
# ---------------------------------------------------------------------------


def _config_com_bf16(tmp_path: Path) -> Path:
    """A config VIVA com a unica diferenca que a t2785 preparou: `codec_recurrent: bf16`."""
    bruto = yaml.safe_load(LIVE.read_text(encoding="utf-8"))
    cold = bruto["settings"]["units"]["scheduler"]["vault"]["cold"]
    assert cold.get("enabled") is True
    cold["codec_recurrent"] = "bf16"
    alvo = tmp_path / "config-bf16.yaml"
    alvo.write_text(yaml.safe_dump(bruto, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    return alvo


def test_cli_recusa_subir_com_chave_sem_backend(tmp_path, monkeypatch):
    from pool_proxy import cli
    _sem_backend(monkeypatch)
    monkeypatch.setenv("POOL_CLIENT_KEY", "test-client-key")
    monkeypatch.delenv(codec_backend.ENV, raising=False)
    monkeypatch.setattr(cli.vault_guard, "acquire", lambda cfg: None)

    def nao_devia(*a, **k):                       # pragma: no cover - guarda
        raise AssertionError("o pool subiu com uma chave de codec sem backend")

    monkeypatch.setattr(cli.web, "run_app", nao_devia)
    monkeypatch.setattr(sys, "argv", ["pool-proxy", "-c", str(_config_com_bf16(tmp_path))])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == codec_backend.EXIT_CODEC_NO_BACKEND == 4


def test_cli_sobe_com_rollback_explicito(tmp_path, monkeypatch):
    from pool_proxy import cli
    _sem_backend(monkeypatch)
    monkeypatch.setenv("POOL_CLIENT_KEY", "test-client-key")
    monkeypatch.setenv(codec_backend.ENV, "0")
    monkeypatch.setattr(cli.vault_guard, "acquire", lambda cfg: None)
    chamou = {"n": 0}

    def run_app(*a, **k):
        chamou["n"] += 1

    monkeypatch.setattr(cli.web, "run_app", run_app)
    monkeypatch.setattr(sys, "argv", ["pool-proxy", "-c", str(_config_com_bf16(tmp_path))])
    cli.main()
    assert chamou["n"] == 1
    assert codec_backend.last()["enforced"] is False


def test_cli_sobe_com_a_config_viva(monkeypatch):
    """A producao de hoje (nenhuma chave de codec) nao pode ser barrada pela guarda nova."""
    from pool_proxy import cli
    _sem_backend(monkeypatch)
    monkeypatch.setenv("POOL_CLIENT_KEY", "test-client-key")
    monkeypatch.setattr(cli.vault_guard, "acquire", lambda cfg: None)
    chamou = {"n": 0}
    monkeypatch.setattr(cli.web, "run_app",
                        lambda *a, **k: chamou.__setitem__("n", chamou["n"] + 1))
    monkeypatch.setattr(sys, "argv", ["pool-proxy", "-c", str(LIVE)])
    cli.main()
    assert chamou["n"] == 1
    assert codec_backend.last()["state"] == codec_backend.STATE_NONE


# ---------------------------------------------------------------------------
# 5) encode: a recusa e' tipada e vem ANTES de escrever
# ---------------------------------------------------------------------------


def test_codec_no_backend_e_uma_recusa_do_codec():
    from pool_proxy import coldcodec, turboquant
    assert issubclass(coldcodec.CodecNoBackend, coldcodec.CodecRefused)

    # A conversao sem backend levanta a classe propria — e nao um `CodecRefused` generico,
    # que era o que o `encode_file` engolia (o no-op mudo da t2785 §2.4).
    orig_np = coldcodec._np
    orig_kernel = turboquant._native_kernel
    try:
        coldcodec._np = None
        turboquant._native_kernel = lambda: None
        with pytest.raises(coldcodec.CodecNoBackend):
            coldcodec._f32_to_bf16(b"\x00\x00\x80\x3f")
        with pytest.raises(coldcodec.CodecNoBackend):
            coldcodec._bf16_to_f32(b"\x80\x3f")
    finally:
        coldcodec._np = orig_np
        turboquant._native_kernel = orig_kernel
    # com o backend do host a conversao volta a funcionar (o gate nao e' um "sempre falha").
    # t2885: num host SEM backend (o venv de producao do control-host nao tem numpy nem o kernel
    # nativo — ver docs/codec-backend.md) essa volta nao e' testavel: o proprio
    # `CodecNoBackend` seria o resultado correto. Skip declarado para o portao remoto do CT
    # nao confundir "nao ha backend neste host" com "a recusa regrediu".
    if coldcodec._np is None and turboquant._native_kernel() is None:
        pytest.skip("host sem backend do codec (numpy/kernel): a volta do backend nao e' "
                    "testavel aqui (o portao local cobre com o codec smoke)")
    assert len(coldcodec._bf16_to_f32(coldcodec._f32_to_bf16(
        b"\x00\x00\x80\x3f"))) == 4


# ---------------------------------------------------------------------------
# 6) `/stats`: a forma do nulo publica o veredito (o painel precisa das chaves)
# ---------------------------------------------------------------------------


def test_stats_do_nulo_publica_codec_backend(monkeypatch):
    from pool_proxy import kvtier_api
    _sem_backend(monkeypatch)
    # a) sem bloco nenhum
    nulo = kvtier_api.NullColdVault(None).stats()
    assert nulo["codec_backend"]["state"] == codec_backend.STATE_OFF
    assert nulo["codec_backend"]["ok"] is True
    assert nulo["codec_no_backend"] == 0
    # b) chave ligada sem backend: o nulo ja' denuncia antes do deploy
    ligado = kvtier_api.NullColdVault(_cold(codec_recurrent="bf16")).stats()
    assert ligado["codec_backend"]["ok"] is False
    assert ligado["codec_backend"]["missing"] == ["codec_recurrent=bf16"]
    # c) e o plugin publicado tem as MESMAS chaves (contrato do `/stats`)
    from pool_proxy import vaultcold
    plugin = vaultcold.ColdVault(VaultColdCfg(enabled=False), "").stats()
    assert "codec_backend" in plugin and "codec_no_backend" in plugin
    assert set(nulo) == set(plugin)


# ---------------------------------------------------------------------------
# 7) portao de pre-deploy: `chave ligada sem backend` e' VERMELHO
# ---------------------------------------------------------------------------


def _carrega(nome: str):
    import importlib.util
    caminho = POOL / "tools" / f"{nome}.py"
    spec = importlib.util.spec_from_file_location(nome, caminho)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_smoke_do_codec_verde_na_config_viva(monkeypatch, tmp_path):
    smoke = _carrega("codec_smoke")
    _sem_backend(monkeypatch)                     # nem backend: nada a exigir mesmo assim
    rel = smoke.smoke(LIVE)
    assert rel["required"] is False and rel["ok"] is True
    assert rel["line"].startswith("codec_backend: nao exigido")
    assert smoke.main(["--config", str(LIVE)]) == 0
    # chave ligada num host sem backend: VERMELHO e o motivo no `error`
    alvo = _config_com_bf16(tmp_path)
    vermelho = smoke.smoke(alvo)
    assert vermelho["required"] is True and vermelho["ok"] is False
    assert vermelho["state"] == codec_backend.STATE_MISSING
    assert smoke.main(["--config", str(alvo), "--json"]) == 10


def test_smoke_do_codec_prova_a_conversao_de_verdade(monkeypatch, tmp_path):
    """Backend presente nao basta: o smoke exercita F32 -> BF16 -> F32 no host."""
    smoke = _carrega("codec_smoke")
    pytest.importorskip("numpy")                  # o caminho que o control-host ganha com a wheel
    prova = smoke.roundtrip()
    assert prova["ok"] is True, prova["error"]
    assert prova["backend"] in ("native", "numpy")
    # e o veredito completo, numa config que exige, usa a prova
    codec_backend.reset()
    rel = smoke.smoke(_config_com_bf16(tmp_path))
    assert rel["required"] is True
    assert rel["ok"] is rel.get("proof", {}).get("ok", False)
    assert rel["proof"]["backend"] == codec_backend.probe()["best"]


def test_portao_traduz_codec_vermelho(monkeypatch):
    g = _carrega("predeploy_gate")
    assert g.CODEC_SMOKE.name == "codec_smoke.py"

    class Fake:
        returncode = 0
        stderr = ""
        stdout = json.dumps({"schema": "codec-smoke/1", "required": True, "ok": False,
                             "state": "falta-backend",
                             "line": "codec_backend: ausente (codec_recurrent=bf16; falta "
                                     "kernel nativo (tools/build_tqkern.sh) ou numpy)",
                             "error": "chave de codec ligada SEM backend"}) + "\n"

    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: Fake())
    res = g.run_codec_smoke(sys.executable, POOL)
    assert res["rc"] == 10 and res["required"] is True
    # verde: o smoke diz ok (nenhuma chave / backend presente)
    class Verde(Fake):
        stdout = json.dumps({"required": False, "ok": True,
                             "line": "codec_backend: nao exigido"}) + "\n"
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: Verde())
    assert g.run_codec_smoke(sys.executable, POOL)["rc"] == 0
    # inconclusivo nunca vira verde por omissao
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(
        g.subprocess.TimeoutExpired(cmd="x", timeout=1)))
    assert g.run_codec_smoke(sys.executable, POOL)["rc"] == 12
    # e a linha do portao explica o vermelho
    texto = g._fmt({"rc": 0, "counts": {}, "novas": [], "failures": [], "seconds": 1.0},
                   None, {"rc": 10, "line": json.loads(Fake.stdout)["line"]})
    assert "VERMELHO" in texto and "codec" in texto
