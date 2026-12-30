# pool-proxy

`pool-proxy` is an asyncio HTTP service that routes OpenAI-compatible requests across heterogeneous inference backends. It uses configured backend capabilities, queue state, and session locality to choose where work runs, and exposes health and scheduling metrics for operators.

## Features

- OpenAI-compatible HTTP endpoints for chat and completion clients.
- Configurable routing, admission control, and backend health collection.
- Session and KV state management, including save and restore paths where supported by an engine.
- Optional engine setup and speech-to-text integrations.
- JSON and Prometheus-style operational metrics.

## Quick start

Requires Python 3.11 or later. Install the dependencies and create a local configuration from the example:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cp config.example.yaml config.yaml
```

Configure backend URLs, capacity, and environment-variable names for credentials in `config.yaml`, then start the service:

```bash
python -m pool_proxy -c config.yaml
```

Run the CPU test suite with `python -m pytest -q`.

## Documentation

- [Documentation index](docs/index.md)
- [Configuration reference](docs/configuration.md)
- [Architecture](docs/architecture.md)
- [Security policy](SECURITY.md)
- [Release history](CHANGELOG.md)

This service does not provide TLS or multi-tenant authorization. Deploy it behind network controls appropriate to your environment and review the security policy before exposing it to untrusted clients.
