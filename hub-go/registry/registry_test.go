package registry

import (
	"testing"
	"time"
)

func TestExactExpiryBoundaryAndRefresh(t *testing.T) {
	clock := time.Unix(10, 0)
	r := New()
	r.now = func() time.Time { return clock }

	r.Beat("node", 1, nil)
	clock = clock.Add(2999 * time.Millisecond)
	if !r.Nodes()["node"]["up"].(bool) {
		t.Fatal("down at 2.999 s")
	}
	clock = clock.Add(time.Millisecond)
	if n := r.Nodes()["node"]; n["up"].(bool) || n["age_s"].(float64) != 3.0 {
		t.Fatalf("at 3.0 s: %v", n)
	}
	r.Beat("node", 2, nil)
	if n := r.Nodes()["node"]; !n["up"].(bool) || n["seq"].(int64) != 2 || n["age_s"].(float64) != 0 {
		t.Fatalf("after refresh: %v", n)
	}
}

func TestANodeSilentForEjectAfterIsEjectedAndRejoinsOnItsNextBeat(t *testing.T) {
	clock := time.Unix(10, 0)
	r := New()
	r.now = func() time.Time { return clock }

	r.Beat("node", 1, map[string]any{"chip": "M1"})
	clock = clock.Add(EjectAfter - time.Millisecond)
	if _, ok := r.Nodes()["node"]; !ok {
		t.Fatal("ejected before 30 s")
	}
	clock = clock.Add(time.Millisecond)
	if n, ok := r.Nodes()["node"]; ok {
		t.Fatalf("still listed at 30 s: %v", n)
	}
	r.Beat("node", 2, nil)
	if n := r.Nodes()["node"]; n["seq"].(int64) != 2 || n["facts"] != nil {
		t.Fatalf("rejoin keeps old facts or seq: %v", n)
	}
}
