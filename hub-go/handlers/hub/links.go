package hub

import "encoding/json"

// TopologyLinks is hub.py topology_links: the pinned route of every probed pair that has no error.
func TopologyLinks(links any) []map[string]any {
	edges := []map[string]any{}
	root, _ := links.(map[string]any)
	pairs, _ := root["pairs"].([]any)
	for _, p := range pairs {
		pair, _ := p.(map[string]any)
		pin, _ := pair["pinned"].(map[string]any)
		if truthy(pair["error"]) || len(pin) == 0 {
			continue
		}
		routes, _ := pair["routes"].([]any)
		for _, rt := range routes {
			route, _ := rt.(map[string]any)
			if route["a_ip"] != pin["a_ip"] || route["b_ip"] != pin["b_ip"] {
				continue
			}
			media, ok := route["media"]
			if !ok {
				media = "?"
			}
			edges = append(edges, map[string]any{"a": pair["a"], "b": pair["b"], "media": media,
				"gbps_a2b": route["gbps_a2b"], "gbps_b2a": route["gbps_b2a"]})
			break
		}
	}
	return edges
}

func truthy(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case bool:
		return x
	case string:
		return x != ""
	case json.Number:
		f, err := x.Float64()
		return err != nil || f != 0
	case float64:
		return x != 0
	case []any:
		return len(x) > 0
	case map[string]any:
		return len(x) > 0
	}
	return true
}
