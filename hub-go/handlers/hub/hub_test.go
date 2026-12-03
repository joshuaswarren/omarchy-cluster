package hub

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestTopologyLinksDrawsOnlyThePinnedRouteOfWorkingPairs(t *testing.T) {
	var links any
	json.Unmarshal([]byte(`{"pairs": [
		{"a": "m1", "b": "m2", "pinned": {"a_ip": "10.0.0.1", "b_ip": "10.0.0.2"}, "routes": [
			{"a_ip": "192.168.1.1", "b_ip": "192.168.1.2", "media": "wifi", "gbps_a2b": 0.4, "gbps_b2a": 0.4},
			{"a_ip": "10.0.0.1", "b_ip": "10.0.0.2", "media": "thunderbolt", "gbps_a2b": 14.5, "gbps_b2a": 15.0}]},
		{"a": "m1", "b": "m3", "error": "probe failed", "routes": []},
		{"a": "m2", "b": "m3", "pinned": null, "routes": [{"a_ip": "x", "b_ip": "y", "media": "wired"}]}]}`), &links)

	got := TopologyLinks(links)
	want := []map[string]any{{"a": "m1", "b": "m2", "media": "thunderbolt", "gbps_a2b": 14.5, "gbps_b2a": 15.0}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	if got := TopologyLinks(nil); len(got) != 0 {
		t.Fatalf("nil links gave %v", got)
	}
}

func TestParseBeatMatchesPythonInt(t *testing.T) {
	for body, want := range map[string]int64{`{"name": "a", "seq": 7.9}`: 7, `{"name": "a", "seq": " 8 "}`: 8, `{"name": "a", "seq": true}`: 1, `{"name": "a"}`: 0} {
		_, seq, _, err := parseBeat(strings.NewReader(body), "")
		if err != nil || seq != want {
			t.Errorf("%s: seq %d err %v, want %d", body, seq, err, want)
		}
	}
	for _, body := range []string{`{"name": "a", "seq": 1e1000}`, `{"name": "a", "seq": "8.0"}`, `{"name": "a", "seq": []}`} {
		if _, _, _, err := parseBeat(strings.NewReader(body), ""); err == nil {
			t.Errorf("%s: want an error", body)
		}
	}
}

func TestFactsDropNonFiniteNegativeAndOutOfRangeNumbers(t *testing.T) {
	_, _, facts, err := parseBeat(strings.NewReader(`{"name": "n", "facts": {"cpus": 1e999, "memory_free_bytes": -1, "load1": 9.3e18, "chip": "M1"}}`), "")
	if err != nil || !reflect.DeepEqual(facts, map[string]any{"chip": "M1"}) {
		t.Fatalf("facts %v err %v", facts, err)
	}
}

func TestTrailingDataAfterTheObjectIsRefusedLikePythonJSON(t *testing.T) {
	for _, body := range []string{`{"name": "n"} garbage`, `{"name": "n"}{"seq": null}`} {
		if _, _, _, err := parseBeat(strings.NewReader(body), ""); err == nil {
			t.Errorf("%s: want an error", body)
		}
	}
	if _, _, _, err := parseBeat(strings.NewReader("{\"name\": \"n\"} \n\t "), ""); err != nil {
		t.Errorf("trailing whitespace refused: %v", err)
	}
}
