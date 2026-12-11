"""Sidecars de GPU que o pool sobe e derruba (STT e embedder) — o fence da troca de setup.

Por que este modulo existe: `App` tem UM hook `before_setup_switch` (o scheduler o chama no
comeco de `switch_setup`, antes do dreno, do save do KV e do stop da engine). Ate' a t2654 o
hook era do sidecar de STT; com o embedder sob demanda passaram a existir DOIS sidecars que
precisam soltar a placa antes da troca, e o combinador daqui e' o que soma os dois.

Fica fora do `app.py` de proposito: o `tests/test_t2499_app_split.py` fixa um teto de linhas
para a composicao, e o combinador e' politica de sidecar, nao composicao do servico.
"""
from __future__ import annotations


def sidecar_fence(*sidecars):
    """Combinador dos `fence()` dos sidecars de GPU (`None` quando nenhum tem atuador).

    Devolve uma corrotina que chama TODOS os fences (sem pular os seguintes quando um falha)
    e devolve `False` se algum falhou — o `switch_setup` trata `False` como falha da troca.
    `None` = nada a derrubar: o scheduler fica sem hook, como antes do produto existir.
    """
    fences = [s.fence for s in sidecars if getattr(s, "actuator", None) is not None]
    if not fences:
        return None

    async def fence_all() -> bool:
        ok = True
        for fence in fences:
            ok = await fence() and ok
        return ok

    return fence_all
