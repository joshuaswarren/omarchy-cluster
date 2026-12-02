package feature_test

import (
	"testing"

	"app/tests"
)

func TestAHeartbeatRegistersTheNodeWithOnlyThePageFacts(t *testing.T) {
	client := tests.New(t)

	client.PostBody("/v1/heartbeat", "application/json",
		[]byte(`{"name": "n", "seq": 1, "facts": {"chip": "M1 Ultra", "load1": 0.5, "memory_free_bytes": true, "secret": "x", "os": 7}}`)).
		AssertOK().AssertJSON(map[string]bool{"ok": true})

	client.GetJSON("/v1/nodes").AssertOK().
		AssertJSONPath("n.seq", 1).
		AssertJSONPath("n.up", true).
		AssertJSONPath("n.facts", map[string]any{"chip": "M1 Ultra", "load1": 0.5})
}

func TestABadHeartbeatIsRefusedAndRegistersNothing(t *testing.T) {
	client := tests.New(t)

	for _, body := range []string{"[]", "null", "{", `{"name": 12}`, `{"seq": 1}`, `{"name": "node", "seq": null}`, `{"name": "n", "facts": []}`} {
		client.PostBody("/v1/heartbeat", "application/json", []byte(body)).AssertStatus(400)
	}

	client.GetJSON("/v1/nodes").AssertOK().AssertJSON(map[string]any{})
}

func TestTheHeaderNamesANodeWhoseBodyHasNoName(t *testing.T) {
	client := tests.New(t)

	client.WithHeader("X-Node-Name", "header-node").
		PostBody("/v1/heartbeat", "application/json", []byte(`{"seq": "8"}`)).AssertOK()

	client.GetJSON("/v1/nodes").AssertJSONPath("header-node.seq", 8)
}

func TestThePagePollsTheTopologyAndUnknownPathsAreJSON404s(t *testing.T) {
	client := tests.New(t)

	client.Get("/").AssertOK().AssertSee("/v1/topology").AssertSee("filter((v) => v != null)")
	client.Get("/nope").AssertStatus(404).AssertJSON(map[string]string{"error": "not found"})
}
