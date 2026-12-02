package registry

import (
	"encoding/json"
	"errors"
	"math"
)

var strFacts = []string{"chip", "os", "gpu_backend"}
var numFacts = []string{"memory_total_bytes", "memory_free_bytes", "load1", "cpus"}

// CleanFacts keeps only the facts the page draws: strings cut to 120 characters, numbers finite and in [0, 2^63).
func CleanFacts(raw any) (map[string]any, error) {
	obj, ok := raw.(map[string]any)
	if !ok {
		return nil, errors.New("heartbeat facts must be a JSON object")
	}
	out := map[string]any{}
	for _, k := range strFacts {
		if s, ok := obj[k].(string); ok {
			if r := []rune(s); len(r) > 120 {
				s = string(r[:120])
			}
			out[k] = s
		}
	}
	for _, k := range numFacts {
		if n, ok := obj[k].(json.Number); ok && isCount(n) {
			out[k] = n
		}
	}
	return out, nil
}

func isCount(n json.Number) bool {
	f, err := n.Float64()
	return err == nil && !math.IsInf(f, 0) && f >= 0 && f < math.Exp2(63)
}
