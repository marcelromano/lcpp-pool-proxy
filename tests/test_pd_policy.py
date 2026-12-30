"""Politica pura de ITL/teto de prompt (`pd_policy`): casos e mutantes.

Porte de `tools/pool-contrato/tests/test_pool_politica_itl.py` (a fonte de
verdade do contrato) sem a comparacao SIMULADA de `sim_slots`, que mora no
meta-repo. CPU pura, sem I/O.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from pool_proxy import pd_policy as pi


def _leitura(**kw) -> pi.LeituraPd:
    base = dict(
        effective_prompt_cap=256, boot_id="b1", n_decoding=2, n_prompting=1,
        oldest_prompt_wait_ms=0.0, itl_p50_ms=50.0, itl_p99_ms=100.0,
        itl_samples=64, itl_window_ms=1000.0,
    )
    return pi.LeituraPd(**{**base, **kw})


def test_implementacao_de_referencia_cumpre_o_contrato():
    assert pi.contrato_itl() == []


# ------------------------------------------------------------- mutantes
class _SemFallback:
    cfg = pi.CONFIG_PADRAO

    def decide(self, leitura, **kw):
        if leitura is None or leitura.medida_ms() is None:
            return pi.DecisaoPd(0, self.cfg.alvo_interativo_ms, False,
                                "sem_fallback", None, None, 128, 2046)
        kw.setdefault("cfg", self.cfg)
        return pi.decide_pd(leitura, **kw)

    def decide_http(self, status, corpo=None, **kw):
        kw.setdefault("cfg", self.cfg)
        return pi.decide_http(status, corpo, **kw)


class _Ignora501:
    cfg = pi.CONFIG_PADRAO

    def decide(self, leitura, **kw):
        kw.setdefault("cfg", self.cfg)
        return pi.decide_pd(leitura, **kw)

    def decide_http(self, status, corpo=None, **kw):
        if status == 501:
            return pi.DecisaoPd(0, self.cfg.alvo_interativo_ms, True,
                                "aplicou_501", None, None, 128, 2046)
        kw.setdefault("cfg", self.cfg)
        return pi.decide_http(status, corpo, **kw)


MUTANTES = {
    # histerese zerada: qualquer ruido dentro da faixa morta troca o teto
    "oscila_sem_histerese": (
        lambda: pi.PoliticaItl(cfg=replace(pi.CONFIG_PADRAO, histerese=0.0,
                                           delta_min_rel=0.0)),
        "histerese na faixa morta",
    ),
    # sem prazo de anti-inanicao: prompt velho espera para sempre com ITL alto
    "inanicao_prefill": (
        lambda: pi.PoliticaItl(cfg=replace(pi.CONFIG_PADRAO, prazo_prompt_ms=1e12)),
        "prompt esperando alem do prazo",
    ),
    "sem_fallback_medida": (lambda: _SemFallback(), "medida ausente (interativo)"),
    "ignora_501": (lambda: _Ignora501(), "engine 501"),
}


@pytest.mark.parametrize("nome", sorted(MUTANTES))
def test_mutante_defeituoso_e_detectado(nome):
    fabrica, onde = MUTANTES[nome]
    achados = pi.contrato_itl(fabrica())
    assert onde in [a.onde for a in achados], achados


# ------------------------------------------------------- contrato / API
def test_corpo_post_fixa_mode_static_share_zero_e_so_muda_teto():
    for corpo in (pi.corpo_post(0), pi.corpo_post(512),
                  pi.corpo_post(512, 25), pi.corpo_post(0, 95),
                  pi.corpo_post(512, 25.0), pi.corpo_post(512, 25.4)):
        assert type(corpo["share"]) is int
    assert pi.corpo_post(0) == {"mode": "static", "share": 0, "max_prompt_tok": 0}
    assert pi.corpo_post(512) == {"mode": "static", "share": 0, "max_prompt_tok": 512}
    assert pi.corpo_post(512, 25) == {"mode": "static", "share": 25, "max_prompt_tok": 512}
    assert pi.corpo_post(512, 25.0) == {"mode": "static", "share": 25, "max_prompt_tok": 512}
    assert pi.corpo_post(0, 95) == {"mode": "static", "share": 95, "max_prompt_tok": 0}
    for ruins in (-1, True, 1.5):
        with pytest.raises(ValueError):
            pi.corpo_post(ruins)
    for ruins in (-1, 96, True, float("nan"), "25"):
        with pytest.raises((ValueError, TypeError)):
            pi.corpo_post(512, ruins)


def test_leitura_de_dict_valida_e_recusa_lixo():
    doc = {
        "effective_prompt_cap": 256, "boot_id": "b1", "n_decoding": 2,
        "n_prompting": 1, "oldest_prompt_wait_ms": 10.0,
        "itl_p50_ms": 40.0, "itl_p99_ms": 90.0, "itl_samples": 8,
        "itl_window_ms": 1000.0,
    }
    leitura = pi.LeituraPd.de_dict(doc)
    assert leitura is not None and leitura.medida_ms() == 90.0
    # sem amostra: janela nula => sem medida
    leitura = pi.LeituraPd.de_dict({**doc, "itl_samples": 0, "itl_window_ms": None})
    assert leitura is not None and leitura.medida_ms() is None
    for ruim in (None, [], {}, {k: v for k, v in doc.items() if k != "boot_id"},
                 {**doc, "boot_id": ""}, {**doc, "effective_prompt_cap": -1},
                 {**doc, "itl_p99_ms": "x"}, {**doc, "n_decoding": True}):
        assert pi.LeituraPd.de_dict(ruim) is None


def test_decide_http_501_e_outros_status_sao_no_op():
    for status in (501, 500, 404, 204):
        d = pi.decide_http(status, None, classe="interativo")
        assert d.aplicar is False and d.max_prompt_tok == 0
        assert d.motivo == ("sem_suporte" if status == 501 else f"http_{status}")


def test_decide_http_200_aceita_dict_e_json():
    doc = {
        "effective_prompt_cap": 0, "boot_id": "b1", "n_decoding": 2,
        "n_prompting": 1, "oldest_prompt_wait_ms": 0.0,
        "itl_p50_ms": None, "itl_p99_ms": None, "itl_samples": 0,
        "itl_window_ms": None,
    }
    d1 = pi.decide_http(200, doc, n_batch=2048, n_ubatch=512, classe="interativo")
    import json
    d2 = pi.decide_http(200, json.dumps(doc), n_batch=2048, n_ubatch=512,
                        classe="interativo")
    assert d1 == d2
    assert d1.max_prompt_tok == 128 and d1.aplicar is True


def test_classe_e_config_invalidas_falham_alto():
    with pytest.raises(ValueError):
        pi.decide_pd(_leitura(), classe="prioridade")
    with pytest.raises(ValueError):
        pi.ConfigItl(histerese=1.0)
    with pytest.raises(ValueError):
        pi.ConfigItl(passo_desce=1.0)
    with pytest.raises(ValueError):
        pi.ConfigItl(passo_sobe=1.0)
    with pytest.raises(ValueError):
        pi.decide_pd(_leitura(), n_batch=0)
    with pytest.raises(ValueError):
        pi.decide_pd(_leitura(), n_batch=2048, n_ubatch=512,
                     cfg=replace(pi.CONFIG_PADRAO, max_prompt_tok=8))


def test_fallback_sem_medida_e_piso_do_ubatch():
    sem = dict(effective_prompt_cap=0, itl_samples=0, itl_p50_ms=None,
               itl_p99_ms=None, itl_window_ms=None)
    d = pi.decide_pd(_leitura(**sem), n_batch=4096, n_ubatch=1024,
                     classe="interativo")
    assert d.piso_tok == 256 and d.max_prompt_tok == 256 and d.aplicar
    d = pi.decide_pd(_leitura(**sem), n_batch=4096, n_ubatch=1024, classe="lote")
    assert d.piso_tok == 256 and d.max_prompt_tok == 1024 and d.aplicar
    # sem medida existente: nunca 0 quando ha lote misto e espaco
    assert pi.contrato_itl() == []


def test_passos_respeitam_limites_min_max():
    cfg = pi.CONFIG_PADRAO
    # teto acima da meta: desce um passo
    d = pi.decide_pd(_leitura(effective_prompt_cap=1024, itl_p99_ms=500.0),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 768 and d.aplicar and d.motivo == "acima_alvo"
    # no piso, nao desce abaixo de n_ubatch // 4
    d = pi.decide_pd(_leitura(effective_prompt_cap=128, itl_p99_ms=500.0),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 128 and not d.aplicar and d.motivo == "limite_piso"
    # teto maximo configuravel limita a subida
    cfg_max = replace(cfg, max_prompt_tok=600)
    d = pi.decide_pd(_leitura(effective_prompt_cap=512, itl_p99_ms=10.0),
                     n_batch=2048, n_ubatch=512, classe="lote",
                     cfg=cfg_max, boot_id_anterior="b1")
    assert d.max_prompt_tok == 600 and d.aplicar
    # espaco do lote e' o teto: encostar no espaco vira sem teto (0)
    d = pi.decide_pd(_leitura(effective_prompt_cap=1800, itl_p99_ms=10.0,
                              n_decoding=1),
                     n_batch=2048, n_ubatch=512, classe="lote",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 0 and d.aplicar


def test_histerese_segura_ruido_e_effective_cap_e_o_valor_real():
    alvo = pi.CONFIG_PADRAO.alvo_interativo_ms
    for v in (alvo * 0.80, alvo * 0.95, alvo * 1.05, alvo * 1.20):
        d = pi.decide_pd(_leitura(effective_prompt_cap=384, itl_p99_ms=v),
                         n_batch=2048, n_ubatch=512, classe="interativo",
                         boot_id_anterior="b1")
        assert d.max_prompt_tok == 384 and not d.aplicar
    # grade da Strata: o efetivo manda; pedido velho nao e' reaplicado
    d = pi.decide_pd(_leitura(effective_prompt_cap=320, itl_p99_ms=alvo),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 320 and not d.aplicar


def test_sem_decode_ou_sem_lote_desliga_o_teto():
    d = pi.decide_pd(_leitura(n_decoding=0, effective_prompt_cap=256),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 0 and d.aplicar and d.motivo == "sem_lote_misto"
    d = pi.decide_pd(_leitura(n_decoding=2048, effective_prompt_cap=256),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 0 and d.teto_tok == 0


def test_anti_inanicao_libera_prompt_mesmo_com_itl_acima_da_meta():
    alvo = pi.CONFIG_PADRAO.alvo_interativo_ms
    d = pi.decide_pd(_leitura(effective_prompt_cap=128, itl_p99_ms=alvo * 4.0,
                              oldest_prompt_wait_ms=pi.CONFIG_PADRAO.prazo_prompt_ms),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 0 and d.aplicar and d.motivo == "anti_inanicao"
    # sem prompt pendente o mesmo atraso nao dispara anti-inanicao
    d = pi.decide_pd(_leitura(effective_prompt_cap=128, itl_p99_ms=alvo * 4.0,
                              n_prompting=0,
                              oldest_prompt_wait_ms=pi.CONFIG_PADRAO.prazo_prompt_ms),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 128 and not d.aplicar


def test_boot_id_novo_reaplica_mesmo_sem_mudar_valor():
    sem = dict(itl_samples=0, itl_p50_ms=None, itl_p99_ms=None, itl_window_ms=None)
    d = pi.decide_pd(_leitura(effective_prompt_cap=128, boot_id="b1", **sem),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 128 and not d.aplicar
    d = pi.decide_pd(_leitura(effective_prompt_cap=128, boot_id="b2", **sem),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.max_prompt_tok == 128 and d.aplicar


def test_alvo_por_classe_interativo_150_lote_500():
    cfg = pi.CONFIG_PADRAO
    assert cfg.alvo_interativo_ms == 150.0 and cfg.alvo_lote_ms == 500.0
    d = pi.decide_pd(_leitura(effective_prompt_cap=1024, itl_p99_ms=900.0),
                     n_batch=2048, n_ubatch=512, classe="lote",
                     boot_id_anterior="b1")
    assert d.alvo_itl_ms == 500.0 and d.max_prompt_tok == 768 and d.aplicar
    d = pi.decide_pd(_leitura(effective_prompt_cap=1024, itl_p99_ms=500.0),
                     n_batch=2048, n_ubatch=512, classe="interativo",
                     boot_id_anterior="b1")
    assert d.alvo_itl_ms == 150.0 and d.max_prompt_tok == 768 and d.aplicar
