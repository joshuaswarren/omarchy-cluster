# omarchy-cluster hub on Laravel Go

A port of `omarchy_cluster/hub.py` to [Laravel Go](https://github.com/laravel/go) (`go.laravel.com` v0.1.0). It runs beside the Python hub and replaces nothing.

Ported routes, with the same status and JSON as the Python hub:

- `POST /v1/heartbeat`: the same name, seq and facts rules as `hub.py`. A bad body gets a 400 and leaves the registry untouched.
- `GET /v1/nodes` and `GET /v1/topology`. Topology reads `~/.local/state/omarchy-cluster/links.json`.
- `GET /` and `/index.html`: the `PAGE` from `hub.py`, embedded byte for byte as `handlers/hub/page.html`.
- Anything else: `404 {"error": "not found"}`.

Known differences:
- A wrong method on a known path, such as `GET /v1/heartbeat`, gets 405. The Python hub answers 404.
- Laravel adds `/up` and security headers.
- Error text in 400 bodies differs.
- `NaN` and `Infinity` tokens in a heartbeat body are a 400. Python's json accepts them and then drops those facts. The agent's `beat_facts` never sends them.

## Build and run

```sh
GOTOOLCHAIN=go1.27.0 go build -trimpath -ldflags="-s -w" -o hub .
GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o hub-darwin-arm64 .
APP_ENV=production APP_DEBUG=false SERVER_HOST=0.0.0.0 SERVER_PORT=8030 ./hub
```

## Check

```sh
GOTOOLCHAIN=go1.27.0 go test -race ./...
python3 parity_check.py http://127.0.0.1:<py> http://127.0.0.1:<go>   # both started with the same HOME
PATH=<dir with hey>:$PATH bash bench.sh <py> <go> <out-dir>
```
