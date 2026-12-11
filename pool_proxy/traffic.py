"""Perfil de setup escolhido pelo TRAFEGO — o parque segue a mistura de demanda (t2941).

Decisao do dono (09/12): **nao existe modelo nem setup "padrao"**. O pool-proxy existe para
alternar perfis de acordo com o trafego, de forma inteligente:

* trafego em UM produto -> o parque serve esse produto com o MAXIMO de capacidade que tem
  (`solo-maximo`: `qwen4` -> `S-Q4`, `27b` -> `S-AG`, `35b` -> `S-MIX`, `inkling` ->
  `S-INK-AMD`, ...);
* trafego em mais de um produto -> um preset COMPARTILHADO que mantem os dois vivos
  (`S-MIX` para `27b`+`35b`, `S-INK-35` para `inkling`+`35b`, ...);
* trafego zero -> o perfil de REPOUSO declarado (`rest_setup`), que e' o unico papel que
  sobra para o que hoje se chama `units.default_mode`.

O desenho completo (sinal, matriz, custo de troca medido, sessoes vivas e plano de
ativacao em etapas) esta em `docs/politica-trafego.md`. Este modulo e' a **politica**: mede,
decide e registra. Quem executa a troca e' o `GlobalScheduler.switch_setup` (dreno -> save do
KV -> para a engine -> sobe a outra -> restore), exatamente como no `/pool/setup`, no
`on_demand` e no `loadswitch`; nao ha' caminho paralelo.

Por que nao reusar `units.on_demand` nem `units.load_switch`:

1. o `OnDemandSetup` dispara na **diferenca simetrica de produtos** (o produto do setup nao
   existe no outro). Aqui o produto pode existir nos dois e o que muda e' a **mistura**;
2. o `LoadSwitch` dispara em **sobrecarga de um produto com o outro ocioso**. Aqui o sinal e'
   a fracao de trafego de cada produto: nao precisa haver sobrecarga (trafego exclusivo de
   Qwen4 num parque em S-MIX nao esta' sobrecarregado — esta' no perfil errado).

Pecas:

===================  ==========================================================
janela              `DemandWindow`: requisicoes, tokens, sessoes ativas e recusas
                     por produto, amostradas a cada `sample_s` em `window_s`.
                     Requisicao/tokens = CHEGADA (enfileiramento); sessao = PRESENCA
                     (lida do cofre, `last_active_at`) — o mesmo pedido nunca conta
                     duas vezes.
matriz demanda      `choose_profile()` (funcao PURA): vetor ativo -> perfil declarado.
                     Sem perfil para a mistura, nao troca (`conflict:<a+b>`).
histerese           `settle_s` (a mistura tem de se manter), `min_dwell_s`,
                     `cooldown_s` (do FIM da troca, nas duas direcoes), `max_hold_s`.
anti-flap           `flap_max_swaps`/`flap_window_s`/`flap_cooldown_s` — a guarda do
                     incidente de 29/11 (4 trocas em 9 min).
sessoes vivas       `_live_block()`: sessao de produto que o alvo perde, usada ha'
                     menos de `live_grace_s`, BLOQUEIA a troca; sessao maior que o
                     slot de destino bloqueia com `session_too_big`.
janela gpu-run      `_window_blocks()`: placa do setup de destino cercada.
dono unico          `units.scheduler.policy: traffic` + `mode: active`: a validacao
                     recusa `on_demand`/`load_switch` ligados junto (um dono).
sombra convivente   `mode: shadow` (t2942): a politica roda AO LADO do dono atual —
                     `on_demand`/`load_switch` continuam trocando de verdade. A sombra
                     decide, publica e registra o que FARIA; quando o dono troca, ela
                     COMPARA o proprio alvo com a troca real (`_observe_switch`:
                     concordou / discordou / nao tinha decisao).
===================  ==========================================================
"""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any, Callable, Iterable

from .config import TrafficCfg, TrafficProfileCfg

log = logging.getLogger("pool_proxy.traffic")

#: Teto de amostras guardadas (rede de seguranca contra config absurda, ex.: janela de 1 h
#: com amostra de 1 s). Mesmo valor do `loadswitch`.
MAX_SAMPLES = 4096


def _profile_products(prof: TrafficProfileCfg) -> frozenset[str]:
    return frozenset(prof.products)


def _order(prof: TrafficProfileCfg) -> tuple:
    """Chave de desempate: MENOS produtos a despejar, MAIOR prioridade, ordem declarada."""
    return (-int(prof.priority or 0),)


def choose_profile(profiles: Iterable[TrafficProfileCfg], active: Iterable[str],
                   rest_setup: str = "", idle: bool = False) -> tuple[str, str] | None:
    """Matriz demanda -> perfil. Funcao PURA (sem scheduler): a regra e' o contrato.

    ``active`` sao os produtos com demanda na janela (ver `DemandWindow.active`).
    Devolve ``(setup, motivo)`` ou ``(None, motivo_do_bloqueio)``:

    * ``{}`` + `idle` -> `rest_setup` (motivo `rest`); sem `rest_setup` -> `sem_trafego`;
    * um produto -> perfil cujo `products` e' EXATAMENTE aquele produto (`solo:<produto>`);
      sem perfil solo declarado, cai no compartilhado que o contem (`fallback:<produto>`);
    * varios produtos -> perfil que CONTEM todos (`shared:<a+b+c>`), desempatado pelo menor
      numero de produtos a despejar e depois por prioridade/ordem;
    * nenhum perfil contem a mistura -> `conflict:<a+b>` (topologia: ex. `qwen4` + `35b`
      disputam a mesma GPU). A politica NAO inventa um alvo.
    """
    ativos = sorted({str(p) for p in active if p})
    perfis = list(profiles)
    if not ativos:
        if rest_setup and idle:
            return rest_setup, "rest"
        return None, ("sem_trafego" if rest_setup else "sem_trafego_sem_repouso")
    alvo = frozenset(ativos)
    if len(ativos) == 1:
        solo = [p for p in perfis if _profile_products(p) == alvo]
        if solo:
            melhor = min(solo, key=lambda p: _order(p))
            return melhor.setup, f"solo:{ativos[0]}"
    candidatos = [p for p in perfis if alvo <= _profile_products(p)]
    if not candidatos:
        return None, "conflict:" + "+".join(ativos)
    melhor = min(candidatos,
                 key=lambda p: (len(_profile_products(p) - alvo),) + _order(p))
    if len(ativos) == 1:
        return melhor.setup, f"fallback:{ativos[0]}"
    return melhor.setup, "shared:" + "+".join(ativos)


class DemandWindow:
    """Contadores de demanda por produto numa janela deslizante de amostras.

    Requisicoes e tokens sao contadores MONOTONICOS acumulados entre amostras (o ciclo do
    scheduler e' 0,25 s e a janela e' medida em segundos): cada amostra leva o DELTA desde a
    anterior, entao nenhum pedido se perde entre dois pontos e nao ha' correlacao artificial.

    Sessoes NAO sao contador: sao um gauge lido na hora da amostra (o cofre ja' guarda a
    ultima atividade de cada sessao).
    """

    def __init__(self, cfg: TrafficCfg, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.clock = clock
        self._samples: deque[dict[str, Any]] = deque(maxlen=MAX_SAMPLES)
        self._req: dict[str, int] = {}
        self._tok: dict[str, int] = {}
        self._unserved: dict[str, int] = {}
        #: `True` quando a ultima chamada de `sample()` ACRESCENTOU uma amostra (o throttling
        #: por `sample_s` devolve a anterior). O ciclo do scheduler e' 0,25 s: sem isto a
        #: politica contaria 4 "ciclos avaliados" por segundo e varreria o cofre de sessoes
        #: a cada ciclo, para uma janela medida em segundos.
        self.appended = False
        #: Totais desde a subida (diagnostico; nao decidem nada).
        self.total_requests = 0
        self.total_tokens = 0

    # ---- entrada ---------------------------------------------------------
    def note_request(self, product: str | None, tokens: int = 0) -> None:
        """Um pedido ADMITIDO do produto (com os tokens que ele promete consumir)."""
        if not product:
            return
        produto = str(product)
        self._req[produto] = self._req.get(produto, 0) + 1
        tok = max(0, int(tokens or 0))
        self._tok[produto] = self._tok.get(produto, 0) + tok
        self.total_requests += 1
        self.total_tokens += tok

    def note_unserved(self, product: str | None) -> None:
        """Uma recusa (`503 setup_unavailable`): demanda que a politica NAO conseguiu servir."""
        if not product:
            return
        produto = str(product)
        self._unserved[produto] = self._unserved.get(produto, 0) + 1

    # ---- amostragem ------------------------------------------------------
    def sample(self, now: float | None = None,
               sessions: dict[str, int] | None = None) -> dict[str, Any]:
        """Amostra no maximo a cada `sample_s`; devolve a amostra mais recente."""
        now = self.clock() if now is None else float(now)
        if self._samples and now - float(self._samples[-1]["at"]) < float(self.cfg.sample_s):
            self.appended = False
            return self._samples[-1]
        amostra = {
            "at": float(now),
            "req": dict(self._req),
            "tok": dict(self._tok),
            "unserved": dict(self._unserved),
            "sessions": {str(k): int(v) for k, v in dict(sessions or {}).items()},
        }
        self._req, self._tok, self._unserved = {}, {}, {}
        self._samples.append(amostra)
        self.appended = True
        self._prune(now)
        return amostra

    def _prune(self, now: float) -> None:
        horizonte = now - float(self.cfg.window_s)
        while len(self._samples) > 1 and float(self._samples[0]["at"]) < horizonte:
            self._samples.popleft()

    # ---- agregados -------------------------------------------------------
    def demand(self, now: float | None = None) -> dict[str, dict[str, Any]]:
        """``{produto: {requests, tokens, share, unserved, sessions}}`` da janela.

        `share` e' a MEDIA das fracoes por amostra (nao a razao dos totais): uma amostra que
        concentra 40 pedidos de um produto nao apaga 10 amostras de trafego do outro.
        """
        now = self.clock() if now is None else float(now)
        self._prune(now)
        out: dict[str, dict[str, Any]] = {}
        fracoes: dict[str, float] = {}
        amostras_com_trafego = 0
        for amostra in self._samples:
            req: dict[str, int] = amostra["req"]
            total = sum(int(v) for v in req.values())
            if total <= 0:
                continue
            amostras_com_trafego += 1
            for produto, n in req.items():
                fracoes[produto] = fracoes.get(produto, 0.0) + (int(n) / total)
        for amostra in self._samples:
            for produto, n in amostra["req"].items():
                dado = out.setdefault(produto, {"requests": 0, "tokens": 0, "share": 0.0,
                                                "unserved": 0, "sessions": 0})
                dado["requests"] += int(n)
            for produto, n in amostra["tok"].items():
                dado = out.setdefault(produto, {"requests": 0, "tokens": 0, "share": 0.0,
                                                "unserved": 0, "sessions": 0})
                dado["tokens"] += int(n)
            for produto, n in amostra["unserved"].items():
                dado = out.setdefault(produto, {"requests": 0, "tokens": 0, "share": 0.0,
                                                "unserved": 0, "sessions": 0})
                dado["unserved"] += int(n)
            for produto, n in (amostra.get("sessions") or {}).items():
                dado = out.setdefault(produto, {"requests": 0, "tokens": 0, "share": 0.0,
                                                "unserved": 0, "sessions": 0})
                # Sessoes: o MAIOR valor da janela (presenca, nao media).
                dado["sessions"] = max(int(dado["sessions"]), int(n))
        for produto, dado in out.items():
            if amostras_com_trafego:
                dado["share"] = round(fracoes.get(produto, 0.0) / amostras_com_trafego, 4)
        return out

    def active(self, now: float | None = None) -> frozenset[str]:
        """Produtos com DEMANDA na janela: `share >= active_min_share` e pedidos, ou recusa.

        `active_min_share` (default 0,1) e' o piso de "trafego de verdade": 1 pedido em 10
        ja' conta. Quem DOMINA a janela e' outra pergunta (`share_min`, aplicada por
        `TrafficPolicy._choose`): um produto dominante manda o parque para o perfil
        solo-maximo dele e o resto vira ruido.
        """
        dem = self.demand(now)
        ativos = set()
        for produto, dado in dem.items():
            if int(dado["unserved"]) >= max(1, int(self.cfg.unserved_min)):
                ativos.add(produto)          # demanda que o parque recusou conta sempre
                continue
            if (int(dado["requests"]) >= int(self.cfg.solo_min_requests)
                    and float(dado["share"]) >= float(self.cfg.active_min_share)):
                ativos.add(produto)
        return frozenset(ativos)

    def samples(self) -> int:
        return len(self._samples)

    def clear(self) -> None:
        """Zera as AMOSTRAS (janela nova depois de uma troca de setup).

        Os contadores PENDENTES (pedidos que chegaram mas ainda nao foram amostrados)
        sobrevivem: sao demanda real que nao foi servida, nao estado do setup que saiu.
        """
        self._samples.clear()


class TrafficPolicy:
    """Politica do perfil por trafego (opt-in `units.scheduler.policy: traffic`)."""

    def __init__(self, cfg: TrafficCfg, scheduler: Any,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.scheduler = scheduler
        self.clock = clock
        self.win = DemandWindow(cfg, clock=clock)
        #: Setup observado no ultimo ciclo (troca feita por fora: `/pool/setup`, janela).
        self._mode_seen: str | None = None
        self._in_setup_since = 0.0
        #: Alvo corrente e desde quando (o `settle_s` conta do ALVO, nao do bloqueio).
        self._target: str | None = None
        self._target_since = 0.0
        self._last_switch_at: float | None = None
        #: Anti-flap: fim de cada troca automatica ainda dentro de `flap_window_s`.
        self._switch_at: list[float] = []
        self._flap_until = 0.0
        self._switches = 0
        self._shadow_hits = 0
        #: Ultima decisao REGISTRADA da sombra, por BORDA: `(alvo, motivo)`. O ciclo do
        #: scheduler e' 0,25 s; sem isto a mesma decisao seria contada ~345 mil vezes por
        #: dia e `pool_traffic_decisions_total{result="shadow"}` nao mediria nada (o criterio
        #: da etapa 1 do desenho e' "200 decisoes").
        self._shadow_last: tuple[str, str] | None = None
        #: Ciclos que apenas CONFIRMARAM a decisao acima (mesma decisao, nenhuma nova).
        self._shadow_holds = 0
        #: Concordancia da sombra com a troca do DONO atual: `(origem, resultado) -> n`.
        self._compare: dict[tuple[str, str], int] = {}
        self._last_compare: dict[str, Any] | None = None
        self._fails = 0
        self.ticks = 0
        self.last_tick_at = 0.0
        self.last_error = ""
        self._last_decision: dict[str, Any] | None = None
        self._blocked_by = ""
        self._blocked_counts: dict[str, int] = {}
        # fila-pool-switch C3: erros medidos pela ESPERA do cliente em `mode: active`.
        #: produto -> [desde quando a demanda dele e' recusada, ja' contou como erro?]
        self._unserved_since: dict[str, list] = {}
        self._misses = 0
        self._misses_total = 0
        #: instante em que a politica caiu para sombra (None = ativa ou nunca caiu).
        self._degraded_at: float | None = None

    # ---- consulta --------------------------------------------------------
    @property
    def degraded(self) -> bool:
        """`mode: active` que caiu para sombra por erros seguidos (C3)."""
        if self._degraded_at is None:
            return False
        rec = float(getattr(self.cfg, "fallback_recover_s", 0.0) or 0.0)
        if rec > 0 and self.clock() - self._degraded_at >= rec:
            log.warning("traffic: %.0fs em fallback; modo ativo religado", rec)
            self._degraded_at, self._misses = None, 0
            self._unserved_since.clear()
            return False
        return True

    @property
    def shadow(self) -> bool:
        return str(self.cfg.mode or "shadow") != "active" or self.degraded

    # ---- custo de troca (C2) --------------------------------------------
    def switch_cost(self, frm: str | None, to: str | None) -> float | None:
        """Custo medido (s) da troca `frm>to` declarado em `switch_cost_s` (None = sem dado)."""
        custo = (getattr(self.cfg, "switch_cost_s", None) or {}).get(f"{frm}>{to}")
        return None if custo is None else float(custo)

    def cooldown_for(self, frm: str | None, to: str | None) -> float:
        """Cooldown efetivo: proporcional ao custo medido do par, teto `cooldown_s`."""
        teto = float(self.cfg.cooldown_s)
        mult = float(getattr(self.cfg, "cooldown_cost_mult", 0.0) or 0.0)
        custo = self.switch_cost(frm, to)
        if mult <= 0 or custo is None:
            return teto
        return min(teto, max(float(getattr(self.cfg, "cooldown_min_s", 0.0) or 0.0),
                             mult * custo))

    # ---- erros medidos pela espera do cliente (C3) ------------------------
    def _check_misses(self, now: float) -> None:
        """Demanda recusada esperando mais que `miss_wait_s` = um erro da politica ativa."""
        if self.shadow or not getattr(self.cfg, "fallback_on_demand", False):
            return
        limite = float(getattr(self.cfg, "miss_wait_s", 180.0))
        for produto, ep in self._unserved_since.items():
            if not ep[1] and now - float(ep[0]) > limite:
                ep[1] = True
                self._misses += 1
                self._misses_total += 1
                log.warning("traffic: erro %d/%d — %s com demanda recusada ha' %.0fs (> %.0fs)",
                            self._misses, int(self.cfg.fallback_misses), produto,
                            now - float(ep[0]), limite)
        if self._misses >= int(getattr(self.cfg, "fallback_misses", 3)):
            self._degraded_at = now
            log.warning("traffic: %d erros seguidos; modo ativo SUSPENSO — on_demand reassume "
                        "a troca (sombra continua medindo)", self._misses)

    def _settle_misses(self, setup: str) -> None:
        """Na troca: episodio do produto agora servido fecha; servido no prazo zera erros."""
        servidos = self.mode_products(setup)
        for produto in [p for p in self._unserved_since if p in servidos]:
            if not self._unserved_since.pop(produto)[1]:
                self._misses = 0

    def owner(self) -> str:
        """Quem e' o DONO da troca automatica agora (t2942).

        Em `mode: active` o dono e' esta politica; em `mode: shadow` ela so' espelha
        o modular ativo ou as politicas legadas. `/stats` publica o dono.
        """
        if not self.shadow:
            return "traffic"
        modular = getattr(self.scheduler, "modular", None)
        if modular is not None and modular.active:
            return "modular"
        donos = []
        if getattr(self.scheduler, "on_demand", None) is not None:
            donos.append("on_demand")
        if getattr(self.scheduler, "load_switch", None) is not None:
            donos.append("load_switch")
        return "+".join(donos) if donos else "none(shadow)"

    def profiles(self) -> list[TrafficProfileCfg]:
        return list(self.cfg.profiles or ())

    def mode_products(self, setup: str | None) -> frozenset[str]:
        """Produtos que o setup serve (placement do YAML, a mesma fonte do `switch_setup`)."""
        modo = self.scheduler.units_cfg.modes.get(setup or "")
        return frozenset(p.product for p in (modo.placements if modo else ()))

    def mode_max_ctx(self, setup: str | None, product: str) -> int:
        """Maior ctx POR SLOT que o setup oferece para o produto (0 = produto ausente)."""
        modo = self.scheduler.units_cfg.modes.get(setup or "")
        if modo is None:
            return 0
        return max((int(p.ctx) for p in modo.placements if p.product == product), default=0)

    # ---- sessoes vivas ---------------------------------------------------
    def _sessions(self, now: float | None = None) -> list[dict[str, Any]]:
        """Sessoes conhecidas pelo cofre (produto, tokens, ultima atividade).

        Le o indice do cofre (`scheduler.vault.records`), que ja' e' a fonte de verdade de
        residencia do pool — a politica nao mantem bookkeeping paralelo de sessao.
        """
        vault = getattr(self.scheduler, "vault", None)
        registros = getattr(vault, "records", None) or {}
        out = []
        for sid, rec in list(registros.items()):
            produto = str(getattr(rec, "product", "") or "")
            if not produto:
                continue
            tokens = max(int(getattr(rec, "tokens", 0) or 0),
                         int(getattr(rec, "prefix_tokens", 0) or 0))
            out.append({
                "session_id": str(sid),
                "product": produto,
                "tokens": tokens,
                "last_active_at": float(getattr(rec, "last_active_at", 0.0) or 0.0),
                "board": getattr(rec, "board", None),
            })
        return out

    def _sessions_by_product(self, now: float) -> dict[str, int]:
        contagem: dict[str, int] = {}
        for sessao in self._sessions(now):
            contagem[sessao["product"]] = contagem.get(sessao["product"], 0) + 1
        return contagem

    def _live_block(self, target: str, now: float) -> str:
        """Prioridade da SESSAO VIVA: devolve o motivo do bloqueio ou "".

        Duas perguntas, na ordem em que o operador as le no `/stats`:

        1. o alvo PERDE um produto com sessao usada ha' menos de `live_grace_s`? Derrubar
           essa sessao e' a unica coisa que a politica nao faz de graca (regra do ADR 7:
           "dropping a live session is how a policy wins an argument with the owner");
        2. a sessao cabe no slot do alvo? Uma sessao de 200k tokens num alvo de 131 072/slot
           e' recusada pelo `check_v4_compatibility` (`ctx_insufficient`) e voltaria a frio:
           85 s de prefill na 3090, 256 s no par (t2934 §2.5). A politica prefere nao trocar.
        """
        if float(self.cfg.live_grace_s) <= 0:
            return ""
        limite = now - float(self.cfg.live_grace_s)
        servidos_alvo = self.mode_products(target)
        for sessao in self._sessions(now):
            if float(sessao["last_active_at"]) < limite:
                continue
            produto = sessao["product"]
            if produto not in servidos_alvo:
                return f"live_session:{produto}"
            teto = self.mode_max_ctx(target, produto)
            if teto and int(sessao["tokens"]) > teto:
                return (f"session_too_big:{produto}:{int(sessao['tokens'])}"
                        f">{teto}")
        return ""

    # ---- medicao / janela ------------------------------------------------
    def note_request(self, product: str | None, tokens: int = 0) -> None:
        self.win.note_request(product, tokens)

    def note_demand(self, product: str | None) -> bool:
        """Recusa de produto (`503 setup_unavailable`): demanda que o parque nao serviu."""
        if not product:
            return False
        self.win.note_unserved(product)
        if self.scheduler is not None and product not in self.mode_products(
                self.scheduler.setup):
            self._unserved_since.setdefault(product, [self.clock(), False])
        return True

    def sample(self, now: float | None = None) -> dict[str, Any]:
        now = self.clock() if now is None else float(now)
        amostra = self.win.sample(now, sessions=self._sessions_by_product(now))
        if self.win.appended:
            # So' uma amostra NOVA conta como ciclo avaliado e justifica republicar as
            # gauges (ver `DemandWindow.appended`).
            self.ticks += 1
            self.last_tick_at = float(now)
            self._publish(now)
        return amostra

    # ---- troca -----------------------------------------------------------
    def note_switch(self, setup: str, frm: str | None = None, *,
                    origin: str = "") -> None:
        """Fim de uma troca de setup (manual, `on_demand`, `load_switch` ou desta politica).

        `origin` diz QUEM trocou (`on_demand`/`load_switch`/`traffic`; vazio = `/pool/setup`,
        janela gpu-run, reconciliacao). Em `mode: shadow` e' o que permite avaliar a sombra
        contra a troca REAL do dono (`_observe_switch`) em vez de so' contra a propria
        opiniao — a metrica da etapa 1 do desenho.
        """
        now = self.clock()
        if self.shadow:
            self._observe_switch(setup, frm, origin, now)
        self._settle_misses(setup)
        self._mode_seen = setup
        self._in_setup_since = now
        self._last_switch_at = now
        self._target, self._target_since = None, 0.0
        # A janela anterior descreve o setup que saiu: comecar de zero evita decidir a
        # proxima troca com amostras do estado que nao existe mais.
        self.win.clear()
        # A decisao registrada era sobre o setup que saiu: a proxima e' uma decisao NOVA.
        self._shadow_last, self._shadow_holds = None, 0

    def _observe_switch(self, setup: str, frm: str | None, origin: str,
                        now: float) -> None:
        """A troca que o DONO fez de fato, vista pela sombra (t2942).

        A pergunta da etapa 1 nao e' "a sombra decide?" e sim "a sombra decidiria o MESMO?" —
        e a unica testemunha e' a troca que o `on_demand`/`load_switch` executou. Tres
        desfechos, contados por origem para o operador ver contra QUEM a sombra discorda:

        ==============  ==========================================================
        `agree`         a sombra tinha decidido exatamente o setup que o dono montou;
        `disagree`      a sombra tinha decidido OUTRO setup (discordancia de verdade);
        `no_decision`   a sombra nao tinha decisao registrada (cega naquele momento).
        ==============  ==========================================================

        Troca que NAO e' do dono automatico (`origin` vazio: `/pool/setup` pinado, janela
        gpu-run, reconciliacao do declarado) tambem entra, com a origem `other`: ela diz
        respeito ao parque e o operador precisa ver a sombra opinando sobre ela.
        """
        alvo, motivo = self._shadow_last if self._shadow_last else ("", "")
        if not alvo:
            resultado = "no_decision"
        elif alvo == setup:
            resultado = "agree"
        else:
            resultado = "disagree"
        origem = str(origin or "other")
        self._compare[(origem, resultado)] = self._compare.get((origem, resultado), 0) + 1
        self._last_compare = {"at": float(now), "from": (frm or ""), "to": setup,
                             "would": alvo, "reason": motivo, "result": resultado,
                             "origin": origem}
        metrics = getattr(self.scheduler, "metrics", None)
        if metrics is not None and hasattr(metrics, "traffic_shadow_agreement"):
            metrics._safe(metrics.traffic_shadow_agreement, origem, resultado)
        log.info("traffic(shadow): o dono (%s) trocou %s -> %s; a sombra queria %s (%s)",
                 origem, frm or "?", setup, alvo or "nada", resultado)

    def note_success(self) -> None:
        self._fails = 0
        self.last_error = ""
        self._switches += 1
        # Anti-flap: SO' troca desta politica conta (a guarda e' do custo que ELA impoe).
        self._note_flap(self.clock())
        if self._last_decision is not None:
            self._last_decision["outcome"] = "ok"

    def note_failure(self, reason: str = "") -> None:
        self._fails += 1
        self.last_error = f"{reason}: troca por trafego falhou"
        if self._last_decision is not None:
            self._last_decision["outcome"] = "failed"
        log.warning("traffic: troca automatica falhou (%dx): %s", self._fails, reason)

    def note_shadow(self, target: str, reason: str) -> None:
        """A decisao que a sombra TOMARIA — registrada por BORDA, nao por ciclo.

        O ciclo do scheduler e' 0,25 s e a decisao se repete enquanto a mistura nao muda:
        contar cada ciclo faria `pool_traffic_decisions_total{result="shadow"}` crescer ~345
        mil por dia e o criterio da etapa 1 ("7 dias ou 200 decisoes") perderia o sentido.
        Uma decisao e' NOVA quando o alvo ou o motivo muda; repetir a mesma so' soma
        `holds` (ha' quanto tempo a sombra sustenta aquela opiniao) — o que o dono vai
        comparar com a troca real em `_observe_switch`.
        """
        chave = (str(target), str(reason))
        if chave == self._shadow_last:
            self._shadow_holds += 1
            if self._last_decision is not None:
                self._last_decision["outcome"] = "shadow"
                self._last_decision["holds"] = int(self._shadow_holds)
            return
        self._shadow_last, self._shadow_holds = chave, 0
        self._shadow_hits += 1
        if self._last_decision is not None:
            self._last_decision["outcome"] = "shadow"
            self._last_decision["holds"] = 0
        metrics = getattr(self.scheduler, "metrics", None)
        if metrics is not None and hasattr(metrics, "traffic_decision"):
            metrics._safe(metrics.traffic_decision, target, reason, "shadow")
        log.info("traffic(shadow): trocaria %s -> %s (%s); nada executado "
                 "(mode: shadow; %d decisoes registradas)",
                 self.scheduler.setup, target, reason, self._shadow_hits)

    def _refuse(self, motivo: str) -> None:
        if motivo != self._blocked_by:
            log.debug("traffic: sem troca (%s)", motivo)
        self._blocked_by = motivo
        self._blocked_counts[motivo] = self._blocked_counts.get(motivo, 0) + 1
        return None

    # ---- guards ----------------------------------------------------------
    def _window_blocks(self, setup: str) -> bool:
        gw = getattr(self.scheduler, "gpu_windows", None)
        if gw is None or not getattr(gw, "enabled", False) or not getattr(gw, "active", False):
            return False
        modo = self.scheduler.units_cfg.modes.get(setup)
        if modo is None:
            return True
        return any(gw.blocked(p.units) for p in modo.placements)

    def _foreign(self, target: str) -> str:
        """Pedido na fila de produto que o alvo NAO serve: a troca daria 503 a ele."""
        servidos = self.mode_products(target)
        for q in self.scheduler.queue:
            if q.dispatched or q.cancelled:
                continue
            produto = str(getattr(q, "product", "") or "")
            if produto and produto not in servidos:
                return f"foreign_queue:{produto}"
        return ""

    def _prune_switches(self, now: float) -> None:
        horizonte = now - float(self.cfg.flap_window_s)
        self._switch_at = [t for t in self._switch_at if t >= horizonte]

    def _note_flap(self, now: float) -> None:
        self._switch_at.append(now)
        self._prune_switches(now)
        if int(self.cfg.flap_max_swaps) > 0 and \
                len(self._switch_at) > int(self.cfg.flap_max_swaps):
            self._flap_until = now + float(self.cfg.flap_cooldown_s)
            log.warning("traffic: %d trocas em %.0fs — flapping declarado; so' `rest_setup` "
                        "ate' %.0fs", len(self._switch_at), float(self.cfg.flap_window_s),
                        self._flap_until)

    # ---- decisao ---------------------------------------------------------
    def decide(self) -> tuple[str, str] | None:
        """(setup, motivo) para trocar AGORA, ou `None` (chamado no ciclo do scheduler)."""
        if self.scheduler is None:
            return None
        now = self.clock()
        cur = self.scheduler.setup
        if cur != self._mode_seen:
            # troca feita por fora desta politica: relogios e janela comecam do zero.
            self._mode_seen = cur
            self._in_setup_since = now
            self._target, self._target_since = None, 0.0
            self.win.clear()
        self.sample(now)
        self._check_misses(now)
        if self.scheduler.switching is not None:
            return self._refuse("switching")
        if self.win.samples() < int(self.cfg.min_samples):
            return self._refuse("amostrando")
        alvo, motivo = self._choose(now)
        if alvo is None:
            return self._refuse(motivo)
        # O relogio do settle conta do ALVO (e nao do ciclo que o viu), como no `loadswitch`
        # o relogio da sobrecarga conta do SINAL: um guarda que segura a troca nao reinicia
        # a histerese.
        if alvo != self._target:
            self._target, self._target_since = alvo, now
        if bool(getattr(getattr(self.scheduler, "unit_router", None), "pinned", False)):
            return self._refuse("pinned")
        if alvo == cur:
            return self._refuse("in_profile")
        if self._last_switch_at is not None and \
                now - self._last_switch_at < self.cooldown_for(cur, alvo):
            return self._refuse("cooldown")
        if now - self._in_setup_since < float(self.cfg.min_dwell_s):
            return self._refuse("min_dwell")
        if now < self._flap_until:
            return self._refuse("flap")
        if self._window_blocks(alvo):
            return self._refuse("gpu_window")
        bloqueio = self._foreign(alvo)
        if bloqueio:
            return self._refuse(bloqueio)
        bloqueio = self._live_block(alvo, now)
        if bloqueio:
            return self._refuse(bloqueio)
        # `max_hold_s` e' o TETO: passado ele no setup atual, a troca deixa de exigir o
        # `settle_s` completo (os guards de custo acima continuam valendo). Sem isso uma
        # mistura que muda devagar nunca vence um settle curto.
        settle = float(self.cfg.settle_s)
        if (float(self.cfg.max_hold_s) > 0
                and now - self._in_setup_since >= float(self.cfg.max_hold_s)):
            settle = 0.0
        if settle > 0 and now - self._target_since < settle:
            return self._refuse("settling")
        self._blocked_by = ""
        self._last_decision = {"setup": alvo, "reason": motivo, "at": float(now),
                               "outcome": "pending", "shadow": self.shadow}
        log.info("traffic: decisao %s -> %s (%s; %s)", cur, alvo, motivo,
                 "shadow: nao executa" if self.shadow else "ativo")
        metrics = getattr(self.scheduler, "metrics", None)
        if metrics is not None and hasattr(metrics, "traffic_decision"):
            metrics._safe(metrics.traffic_decision, alvo, motivo, "decided")
        return alvo, motivo

    def _choose(self, now: float) -> tuple[str | None, str]:
        """Aplica `choose_profile` com a janela atual, a dominancia e o relogio de ociosidade."""
        dem = self.win.demand(now)
        ativos = self.win.active(now)
        # Dominancia: com DOIS ou mais produtos ativos, se um deles concentra `share_min`
        # do trafego o perfil e' o solo-maximo DELE — o residuo e' ruido (regra do dono:
        # "trafego so' em um modelo -> o maximo da capacidade para ele").
        if len(ativos) > 1:
            dominantes = sorted(p for p in ativos
                                if float(dem.get(p, {}).get("share", 0.0))
                                >= float(self.cfg.share_min))
            if len(dominantes) == 1:
                ativos = frozenset(dominantes)
        ociosidade = max(float(self._in_setup_since),
                         float(self._last_switch_at or 0.0))
        idle = bool(float(self.cfg.idle_s) > 0
                    and now - ociosidade >= float(self.cfg.idle_s))
        escolha = choose_profile(self.profiles(), ativos,
                                 rest_setup=self.cfg.rest_setup, idle=idle)
        if escolha is None:                       # pragma: no cover - contrato de tipos
            return None, "sem_trafego"
        alvo, motivo = escolha
        if alvo is None:
            return None, motivo
        if alvo not in self.scheduler.units_cfg.modes:
            return None, f"setup_desconhecido:{alvo}"
        return alvo, motivo

    # ---- observabilidade -------------------------------------------------
    def _publish(self, now: float) -> None:
        metrics = getattr(self.scheduler, "metrics", None)
        if metrics is None or not hasattr(metrics, "set_traffic"):
            return
        dem = self.win.demand(now)
        metrics._safe(metrics.set_traffic, self.shadow, self.scheduler.setup,
                      self._target or "", self._blocked_by,
                      {produto: {"share": dado["share"], "requests": dado["requests"],
                                 "tokens": dado["tokens"],
                                 "unserved": dado["unserved"]}
                       for produto, dado in dem.items()})

    def _agreement(self, now: float) -> dict[str, Any]:
        """Bloco `agreement` do `/stats` (t2942): concordou, discordou ou estava cega."""
        totais = {"agree": 0, "disagree": 0, "no_decision": 0}
        por_origem: dict[str, dict[str, int]] = {}
        for (origem, resultado), n in sorted(self._compare.items()):
            totais[resultado] = totais.get(resultado, 0) + int(n)
            por_origem.setdefault(origem, {})[resultado] = int(n)
        com_opiniao = totais["agree"] + totais["disagree"]
        ultimo = None
        if self._last_compare is not None:
            ultimo = {**self._last_compare,
                      "age_s": round(max(0.0, now - float(self._last_compare["at"])), 1)}
        return {
            **totais,
            "evaluated": int(sum(totais.values())),
            "agree_ratio": (round(totais["agree"] / com_opiniao, 3) if com_opiniao else None),
            "by_origin": por_origem,
            "last": ultimo,
        }

    def exposure(self) -> dict:
        """`ticks` x `decisions` x `blocked_by` modal (a mesma prova de vida do `loadswitch`)."""
        modal = ""
        if self._blocked_counts:
            modal = min(self._blocked_counts.items(),
                        key=lambda kv: (-int(kv[1]), str(kv[0])))[0]
        return {
            "ticks": int(self.ticks),
            "decisions": int(self._shadow_hits) + int(self._switches),
            "blocked_by": {str(k): int(v) for k, v in sorted(self._blocked_counts.items())},
            "blocked_by_modal": modal,
        }

    def snapshot(self) -> dict[str, Any]:
        now = self.clock()
        dem = self.win.demand(now)
        ativos = self.win.active(now)
        self._prune_switches(now)
        return {
            "mode": str(self.cfg.mode),
            "shadow": self.shadow,
            # t2942: quem manda no parque agora. Em `shadow` o dono e' o `on_demand` e/ou o
            # `load_switch` e esta politica so' espelha; em `active` e' ela.
            "owner": self.owner(),
            "policy": str(getattr(self.scheduler.units_cfg.scheduler, "policy", "mode")),
            "setup": self.scheduler.setup,
            "target": self._target,
            "target_age_s": (None if not self._target
                             else round(max(0.0, now - self._target_since), 1)),
            "rest_setup": str(self.cfg.rest_setup),
            "profiles": [{"setup": p.setup, "products": sorted(p.products),
                          "priority": int(p.priority or 0)} for p in self.profiles()],
            "demand": {produto: {"requests": int(dado["requests"]),
                                 "tokens": int(dado["tokens"]),
                                 "share": float(dado["share"]),
                                 "unserved": int(dado["unserved"]),
                                 "sessions": int(dado["sessions"])}
                       for produto, dado in sorted(dem.items())},
            "active": sorted(ativos),
            "sessions": len(self._sessions(now)),
            "window": {"window_s": float(self.cfg.window_s),
                       "sample_s": float(self.cfg.sample_s),
                       "samples": int(self.win.samples()),
                       "min_samples": int(self.cfg.min_samples)},
            "limits": {"share_min": float(self.cfg.share_min),
                       "active_min_share": float(self.cfg.active_min_share),
                       "solo_min_requests": int(self.cfg.solo_min_requests),
                       "settle_s": float(self.cfg.settle_s),
                       "idle_s": float(self.cfg.idle_s),
                       "cooldown_s": float(self.cfg.cooldown_s),
                       "min_dwell_s": float(self.cfg.min_dwell_s),
                       "max_hold_s": float(self.cfg.max_hold_s),
                       "live_grace_s": float(self.cfg.live_grace_s),
                       "flap_max_swaps": int(self.cfg.flap_max_swaps),
                       "flap_window_s": float(self.cfg.flap_window_s)},
            "in_setup_age_s": round(max(0.0, now - self._in_setup_since), 1),
            "cooldown_left_s": (0.0 if self._last_switch_at is None else
                                round(max(0.0, float(self.cfg.cooldown_s)
                                          - (now - self._last_switch_at)), 1)),
            "flap_until_s": (0.0 if now >= self._flap_until
                             else round(self._flap_until - now, 1)),
            "switches_in_window": len(self._switch_at),
            "blocked_by": self._blocked_by,
            "blocked_by_counts": {k: int(v) for k, v in sorted(self._blocked_counts.items())},
            "ticks": int(self.ticks),
            "last_tick_age_s": (None if self.last_tick_at <= 0
                                else round(max(0.0, now - self.last_tick_at), 1)),
            "switches": int(self._switches),
            "shadow_decisions": int(self._shadow_hits),
            "shadow_holds": int(self._shadow_holds),
            # t2942: concordancia da sombra com a troca que o DONO fez (agregada por origem).
            # `agree_ratio` e' sobre as trocas em que a sombra TINHA opiniao (`agree +
            # disagree`): `no_decision` conta como avaliacao, mas nao como discordancia.
            "agreement": self._agreement(now),
            "decisions_since_boot": int(self._shadow_hits) + int(self._switches),
            "fails": int(self._fails),
            "last_error": self.last_error,
            # fila-pool-switch C2/C3
            "cooldown_effective_s": (round(self.cooldown_for(self.scheduler.setup,
                                                             self._target), 1)
                                     if self._target else float(self.cfg.cooldown_s)),
            "fallback_on_demand": bool(getattr(self.cfg, "fallback_on_demand", False)),
            "degraded": self.degraded,
            "misses": int(self._misses),
            "misses_total": int(self._misses_total),
            "unserved_waiting": {p: round(now - float(ep[0]), 1)
                                 for p, ep in sorted(self._unserved_since.items())},
            "last_decision": (None if self._last_decision is None else {
                **self._last_decision,
                "age_s": round(max(0.0, now - float(self._last_decision.get("at") or 0.0)), 1),
            }),
        }
