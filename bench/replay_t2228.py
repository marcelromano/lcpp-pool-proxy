"""CPU-only slot replay; no production connections, GPU, or model weights.

Run from any cwd: python containers/pool-proxy/bench/replay_t2228.py
Replays the session/turn order and token counts in t2228's turns.jsonl over
loopback HTTP. Synthetic prefixes identify sessions; this tests routing, NOT
model quality, tokenization, TTFT or the original engine's RAM cache policy.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import aiohttp
from aiohttp import web
from pool_proxy import config
from pool_proxy.app import slot_payload
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, ThermalState

SOURCE = ROOT.parents[1] / 'ai_docs/reports/data-diag/t2228/sweep/part2-sfn/s-fn/turns.jsonl'


class FakeSlots:
    """Strict two-slot engine: reject invalid IDs instead of silently remapping."""
    def __init__(self):
        self.slots = [None, None]

    async def inspect(self, request):
        return web.json_response([
            {'id': i, 'session': s['session'] if s else None,
             'n_tokens': s['tokens'] if s else 0, 'is_processing': False}
            for i, s in enumerate(self.slots)
        ])

    async def chat(self, request):
        body = await request.json()
        slot = body.get('id_slot')
        if type(slot) is not int or slot not in (0, 1):
            return web.json_response({'error': 'invalid id_slot'}, status=400)
        sid = body['messages'][0]['content']
        old = self.slots[slot]
        cache = min(old['tokens'], body['prompt_tokens'] - 1) if old and old['session'] == sid else 0
        self.slots[slot] = {'session': sid, 'tokens': body['prompt_tokens'] + 48}
        return web.json_response({'timings': {'cache_n': cache}, 'id_slot': slot})


async def make_scheduler():
    cfg = config.load(str(ROOT / 'deploy/setups/s-fn.yaml'))
    cfg.settings.units.scheduler.checkpoint_on_turn = False
    sched = GlobalScheduler(cfg.settings.units, {b.name: b for b in cfg.backends})
    sched.setup = 'S-FN'
    sched._init_boards_for_setup('S-FN')
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=ThermalState(required=False)))
    return sched


async def start_fake():
    engine = FakeSlots()
    app = web.Application()
    app.router.add_get('/slots', engine.inspect)
    app.router.add_post('/v1/chat/completions', engine.chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f'http://127.0.0.1:{port}'


async def forward(client, url, lease, sid, tokens):
    body = slot_payload({'messages': [{'role': 'user', 'content': sid}],
                         'prompt_tokens': tokens}, slot=lease.slot,
                        reuse_tokens=lease.cache_reuse_tokens, slot_pick='proxy')
    async with client.post(url + '/v1/chat/completions', json=body) as response:
        assert response.status == 200
        return await response.json()


async def replay(source=SOURCE):
    rows = [json.loads(line) for line in Path(source).read_text().splitlines() if line]
    sched = await make_scheduler()
    runners, urls = [], {}
    results = []
    try:
        for name in sched.boards:
            runner, url = await start_fake()
            runners.append(runner)
            urls[name] = url
        async with aiohttp.ClientSession() as client:
            # Preserve the recorded completion order. First turns on each board
            # stay leased together, exercising the two concurrent reservations.
            held = {}
            for row in rows:
                sid, name = row['session'], row['pool_backend']
                product = sched.boards[name].product
                if row['turn'] > 0:
                    for key in list(held):
                        if held[key].board == name:
                            held.pop(key).release()
                lease = await sched.submit(sid, product, row['prompt_total_n'], 48)
                try:
                    response = await forward(client, urls[name], lease, sid, row['prompt_total_n'])
                    await sched.complete_turn(lease, row['prompt_total_n'] + 48)
                    async with client.get(urls[name] + '/slots') as r:
                        slots = await r.json()
                    assert slots[lease.slot]['session'] == sid
                    results.append({'session': sid, 'turn': row['turn'], 'slot': lease.slot,
                                    'cache_n': response['timings']['cache_n']})
                except BaseException:
                    lease.release()
                    raise
                if row['turn'] == 0:
                    held[sid] = lease
                else:
                    lease.release()
            for lease in held.values():
                lease.release()
        cold = sum(r['turn'] > 0 and r['cache_n'] == 0 for r in results)
        return {'source': str(source), 'requests': len(results),
                'warm_turns': sum(r['turn'] > 0 for r in results),
                'improper_cold_reuse': cold, 'turns': results}
    finally:
        for runner in runners:
            await runner.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    args = parser.parse_args()
    result = asyncio.run(replay(args.source))
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result['improper_cold_reuse']))
