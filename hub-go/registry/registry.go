// Package registry keeps the last heartbeat of every node, as omarchy_cluster/hub.py Registry does.
package registry

import (
	"math"
	"sync"
	"time"
)

// UpAfter is one heartbeat interval with jitter grace.
const UpAfter = 3 * time.Second

// EjectAfter is thirty missed beats: the node left or its agent died. A later beat rejoins it.
const EjectAfter = 30 * time.Second

type entry struct {
	at  time.Time
	seq int64
}

type Registry struct {
	mu    sync.Mutex
	last  map[string]entry
	facts map[string]map[string]any
	now   func() time.Time
}

func New() *Registry {
	return &Registry{last: map[string]entry{}, facts: map[string]map[string]any{}, now: time.Now}
}

// Beat records a heartbeat; empty facts keep the node's previous facts.
func (r *Registry) Beat(name string, seq int64, facts map[string]any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.last[name] = entry{r.now(), seq}
	if len(facts) > 0 {
		r.facts[name] = facts
	}
}

// Nodes ejects every node silent for EjectAfter, then answers name -> {age_s, seq, up[, facts]}.
func (r *Registry) Nodes() map[string]map[string]any {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := r.now()
	out := make(map[string]map[string]any, len(r.last))
	for name, e := range r.last {
		age := now.Sub(e.at)
		if age >= EjectAfter {
			delete(r.last, name)
			delete(r.facts, name)
			continue
		}
		node := map[string]any{"age_s": math.Round(age.Seconds()*1000) / 1000, "seq": e.seq, "up": age < UpAfter}
		if f, ok := r.facts[name]; ok {
			node["facts"] = f
		}
		out[name] = node
	}
	return out
}
