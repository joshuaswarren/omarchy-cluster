package services

import (
	"context"

	laravel "go.laravel.com"
	"go.laravel.com/config"

	"app/registry"
)

type Services struct {
	Registry *registry.Registry
}

func New(env *config.Env, app *laravel.App) Services {
	return Services{Registry: registry.New()}
}

func From(ctx context.Context) *Services {
	return laravel.ServicesOf[*Services](ctx)
}
