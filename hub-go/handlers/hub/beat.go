package hub

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"math"
	"strconv"
	"strings"

	"app/registry"
)

var errTooLong = errors.New("heartbeat body length must be between 0 and 65536 bytes")

// parseBeat reads a heartbeat body the way hub.py does: empty means {}, name falls back to X-Node-Name, seq is int(seq).
func parseBeat(body io.Reader, headerName string) (string, int64, map[string]any, error) {
	raw, err := io.ReadAll(io.LimitReader(body, maxBody+1))
	if err != nil {
		return "", 0, nil, err
	}
	if len(raw) > maxBody {
		return "", 0, nil, errTooLong
	}
	if len(bytes.TrimSpace(raw)) == 0 {
		raw = []byte("{}")
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var req any
	if err := dec.Decode(&req); err != nil {
		return "", 0, nil, err
	}
	// json.loads refuses anything after the value except whitespace.
	if err := dec.Decode(new(any)); err != io.EOF {
		return "", 0, nil, errors.New("extra data after the heartbeat JSON")
	}
	obj, ok := req.(map[string]any)
	if !ok {
		return "", 0, nil, errors.New("heartbeat body must be a JSON object")
	}
	name, isStr := obj["name"].(string)
	if truthy(obj["name"]) && !isStr {
		return "", 0, nil, errors.New("name must be a nonempty string")
	}
	if name == "" {
		name = headerName
	}
	if name == "" {
		return "", 0, nil, errors.New("name must be a nonempty string")
	}
	var facts map[string]any
	if f, set := obj["facts"]; set {
		if facts, err = registry.CleanFacts(f); err != nil {
			return "", 0, nil, err
		}
	}
	seq, err := pyInt(obj["seq"], obj["seq"] == nil && !has(obj, "seq"))
	if err != nil {
		return "", 0, nil, err
	}
	return name, seq, facts, nil
}

func has(obj map[string]any, k string) bool {
	_, ok := obj[k]
	return ok
}

// pyInt mirrors Python int() on a decoded JSON value: numbers truncate, digit strings parse, bools are 0/1.
func pyInt(v any, missing bool) (int64, error) {
	if missing {
		return 0, nil
	}
	switch x := v.(type) {
	case bool:
		if x {
			return 1, nil
		}
		return 0, nil
	case json.Number:
		if i, err := x.Int64(); err == nil {
			return i, nil
		}
		f, err := x.Float64()
		if err != nil || math.IsInf(f, 0) || math.Abs(f) >= math.Exp2(63) {
			return 0, errors.New("seq out of range")
		}
		return int64(f), nil
	case string:
		i, err := strconv.ParseInt(strings.TrimSpace(strings.ReplaceAll(x, "_", "")), 10, 64)
		if err != nil {
			return 0, errors.New("invalid literal for int(): " + strconv.Quote(x))
		}
		return i, nil
	}
	return 0, errors.New("seq must be a number")
}
