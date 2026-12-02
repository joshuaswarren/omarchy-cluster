package bootstrap

import (
	laravel "go.laravel.com"
	"go.laravel.com/config"
	"go.laravel.com/middleware"

	"app/routes"
	"app/services"
)

func Options() laravel.Options {
	return laravel.Options{
		Routes: laravel.Routes{
			Bare:   routes.Hub,
			Health: "/up",
		},
		Middleware: func(m *laravel.Middleware, cfg *config.Config) {
			// Agents reach the hub by LAN or Tailscale address, never by one APP_URL host.
			m.Remove(middleware.TrustHosts{})
		},
		Services: laravel.BuildServices(services.New),
	}
}
