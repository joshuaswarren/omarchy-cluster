package routes

import (
	"net/http"

	"go.laravel.com/config"
	"go.laravel.com/routing"
	"go.laravel.com/web"

	"app/handlers/hub"
)

func Hub(route *routing.Router, cfg *config.Config) {
	route.Get("/", hub.Page)
	route.Get("/index.html", hub.Page)
	route.Get("/v1/nodes", hub.Nodes)
	route.Get("/v1/topology", hub.Topology)
	route.Post("/v1/heartbeat", hub.Heartbeat)

	route.Fallback(func(*web.Request) *web.Response {
		return web.JSON(map[string]string{"error": "not found"}).WithStatus(http.StatusNotFound)
	})
}
