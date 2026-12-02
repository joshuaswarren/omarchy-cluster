package hub

import (
	_ "embed"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"go.laravel.com/web"

	"app/services"
)

// page.html is omarchy_cluster/hub.py PAGE, byte for byte.
//
//go:embed page.html
var page string

const maxBody = 64 * 1024

func Page(r *web.Request) *web.Response {
	return web.HTML(page)
}

func Nodes(r *web.Request) *web.Response {
	return web.JSON(services.From(r).Registry.Nodes())
}

func Topology(r *web.Request) *web.Response {
	host, _ := os.Hostname()
	host, _, _ = strings.Cut(host, ".")
	return web.JSON(map[string]any{
		"host":  host,
		"nodes": services.From(r).Registry.Nodes(),
		"links": TopologyLinks(loadLinks()),
	})
}

// Heartbeat follows hub.py do_POST: 400 with the reason for a bad body, and the registry stays untouched.
func Heartbeat(r *web.Request) *web.Response {
	if r.ContentLength > maxBody {
		return fail(errTooLong.Error())
	}
	name, seq, facts, err := parseBeat(r.Body, r.Header.Get("X-Node-Name"))
	if err != nil {
		return fail(err.Error())
	}
	services.From(r).Registry.Beat(name, seq, facts)
	return web.JSON(map[string]bool{"ok": true})
}

func fail(reason string) *web.Response {
	return web.JSON(map[string]string{"error": reason}).WithStatus(http.StatusBadRequest)
}

func loadLinks() any {
	home, _ := os.UserHomeDir()
	b, err := os.ReadFile(filepath.Join(home, ".local/state/omarchy-cluster/links.json"))
	if err != nil {
		return nil
	}
	var links any
	if json.Unmarshal(b, &links) != nil {
		return nil
	}
	return links
}
