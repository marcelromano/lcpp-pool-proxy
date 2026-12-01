"""Cadeia de handoff (RESTRUCTURE §4 S15): a ordem dos planejadores num dono so'.


Antes, `app.py` chamava `self.contention.attempt(...)`, depois `self.cold_handoff.attempt(...)`


e depois `self.swap35.attempt(...)`, **duas vezes** (caminho com scheduler e caminho sem


scheduler), com o mesmo `if ... is None: ...` copiado. A ordem e' comportamento: contencao


decide antes do cold, o cold antes da janela 35B. Ela passa a ser uma lista explicita


(`PLANNERS`), e o unico lugar que itera e' `HandoffChain.attempt`.


Contrato preservado: cada planejador devolve a resposta pronta (`web.StreamResponse`) ou


`None`; o primeiro que responde encerra a cadeia, e `None` em todos significa "segue o


caminho normal" (fila/admissao). Nada de decisao nova mora aqui.


"""


from __future__ import annotations


PLANNERS: tuple[str, ...] = ("contention", "cold_handoff", "swap35")


class HandoffChain:
    """A lista ordenada de planejadores do `App`, lida **na hora** do pedido.

    Guardar o `App` (e nao os planejadores) e' de proposito: os testes substituem
    `app.contention`/`app.swap35` por duplos depois de montar o `App`, e a cadeia tem de
    ver o duplo. O custo e' tres `getattr` por handoff.
    """

    planners = PLANNERS

    def __init__(self, app) -> None:
        self.app = app

    def ordered(self) -> list:
        """Os planejadores na ordem do contrato (o que `attempt` vai consultar)."""
        return [getattr(self.app, name) for name in self.planners]

    async def attempt(self, request, raw: bytes, body: dict, info):
        """Primeira resposta entre os planejadores; `None` = nenhum quis responder."""
        for planner in self.ordered():
            resp = await planner.attempt(request, raw, body, info)
            if resp is not None:
                return resp
        return None
