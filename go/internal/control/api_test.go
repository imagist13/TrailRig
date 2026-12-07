package control

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"github.com/trailrig/trailrig/go/internal/shard"
)

func testStore(t *testing.T) *Store {
	t.Helper()
	store, err := OpenStore(filepath.Join(t.TempDir(), "control.db"))
	if err != nil {
		t.Fatalf("OpenStore: %v", err)
	}
	t.Cleanup(func() {
		if err = store.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})
	return store
}

func testServer(t *testing.T, store *Store, token string) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(NewAPI(store, token, nil).Routes())
	t.Cleanup(server.Close)
	return server
}

func request(t *testing.T, server *httptest.Server, method, path string, body any, token string) (int, []byte) {
	t.Helper()
	var reader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("marshal request: %v", err)
		}
		reader = bytes.NewReader(data)
	}
	req, err := http.NewRequest(method, server.URL+path, reader)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := server.Client().Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, path, err)
	}
	defer resp.Body.Close()
	payload, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read response: %v", err)
	}
	return resp.StatusCode, payload
}

func decode[T any](t *testing.T, payload []byte) T {
	t.Helper()
	var value T
	if err := json.Unmarshal(payload, &value); err != nil {
		t.Fatalf("decode %s: %v", payload, err)
	}
	return value
}

func task(id string) TaskSubmission {
	return TaskSubmission{
		TaskID: id,
		Task:   json.RawMessage(`{"prompt":"say hello","expected":"hello"}`),
	}
}

// balancedTasks returns at least perShard task ids for every shard.
func balancedTasks(perShard, shardCount int) []TaskSubmission {
	counts := make([]int, shardCount)
	var tasks []TaskSubmission
	for index := 0; len(tasks) < perShard*shardCount || !full(counts, perShard); index++ {
		id := "task-" + string(rune('a'+index%26)) + string(rune('0'+index/26))
		owner := shard.Index(id, shardCount)
		if counts[owner] >= perShard {
			continue
		}
		counts[owner]++
		tasks = append(tasks, task(id))
	}
	return tasks
}

func full(counts []int, want int) bool {
	for _, count := range counts {
		if count < want {
			return false
		}
	}
	return true
}

func TestSubmitExpandsEpisodesByShard(t *testing.T) {
	store := testStore(t)
	server := testServer(t, store, "")

	submission := ExperimentSubmission{
		ExperimentID: "exp-1",
		ShardCount:   2,
		GroupSize:    2,
		Tasks:        balancedTasks(2, 2),
	}
	status, payload := request(t, server, http.MethodPost, "/v1/experiments", submission, "")
	if status != http.StatusCreated {
		t.Fatalf("submit: status %d body %s", status, payload)
	}
	created := decode[map[string]any](t, payload)
	if created["episodes"].(float64) != float64(len(submission.Tasks)*2) {
		t.Fatalf("episodes = %v, want %d", created["episodes"], len(submission.Tasks)*2)
	}

	status, payload = request(t, server, http.MethodGet, "/v1/experiments/exp-1", nil, "")
	if status != http.StatusOK {
		t.Fatalf("get: status %d body %s", status, payload)
	}
	summary := decode[ExperimentSummary](t, payload)
	if summary.Episodes != len(submission.Tasks)*2 {
		t.Fatalf("summary episodes = %d", summary.Episodes)
	}
	if summary.Statuses["pending"] != summary.Episodes {
		t.Fatalf("statuses = %v", summary.Statuses)
	}
	if summary.Terminal {
		t.Fatal("pending experiment reported terminal")
	}
	shardTotal := 0
	for _, count := range summary.ShardCounts {
		shardTotal += count
	}
	if shardTotal != summary.Episodes {
		t.Fatalf("shard counts %v do not cover %d episodes", summary.ShardCounts, summary.Episodes)
	}

	groups := map[string]int{}
	for _, result := range summary.Results {
		if want := shard.Index(result.TaskID, 2); result.ShardIndex != want {
			t.Fatalf("task %s in shard %d, want %d", result.TaskID, result.ShardIndex, want)
		}
		groups[result.TaskID]++
	}
	for taskID, samples := range groups {
		if samples != 2 {
			t.Fatalf("task %s has %d samples, want 2", taskID, samples)
		}
	}
}

func TestSubmitValidation(t *testing.T) {
	store := testStore(t)
	server := testServer(t, store, "")

	cases := []struct {
		name       string
		submission ExperimentSubmission
	}{
		{"empty id", ExperimentSubmission{ShardCount: 1, GroupSize: 1, Tasks: []TaskSubmission{task("a")}}},
		{"zero shards", ExperimentSubmission{ExperimentID: "e", GroupSize: 1, Tasks: []TaskSubmission{task("a")}}},
		{"zero group", ExperimentSubmission{ExperimentID: "e", ShardCount: 1, Tasks: []TaskSubmission{task("a")}}},
		{"no tasks", ExperimentSubmission{ExperimentID: "e", ShardCount: 1, GroupSize: 1}},
		{"missing task id", ExperimentSubmission{ExperimentID: "e", ShardCount: 1, GroupSize: 1, Tasks: []TaskSubmission{{Task: json.RawMessage(`{}`)}}}},
		{"duplicate task", ExperimentSubmission{ExperimentID: "e", ShardCount: 1, GroupSize: 1, Tasks: []TaskSubmission{task("a"), task("a")}}},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			status, payload := request(t, server, http.MethodPost, "/v1/experiments", testCase.submission, "")
			if status != http.StatusBadRequest {
				t.Fatalf("status %d body %s", status, payload)
			}
		})
	}

	valid := ExperimentSubmission{ExperimentID: "dup", ShardCount: 1, GroupSize: 1, Tasks: []TaskSubmission{task("a")}}
	if status, payload := request(t, server, http.MethodPost, "/v1/experiments", valid, ""); status != http.StatusCreated {
		t.Fatalf("first submit: status %d body %s", status, payload)
	}
	if status, payload := request(t, server, http.MethodPost, "/v1/experiments", valid, ""); status != http.StatusConflict {
		t.Fatalf("duplicate submit: status %d body %s", status, payload)
	}
}

func TestRegisterEnforcesSingleShardOwner(t *testing.T) {
	store := testStore(t)
	server := testServer(t, store, "")

	registration := WorkerRegistration{WorkerID: "w0", ShardIndex: 0, ShardCount: 2, Capacity: 2}
	if status, payload := request(t, server, http.MethodPost, "/v1/workers/register", registration, ""); status != http.StatusCreated {
		t.Fatalf("register w0: status %d body %s", status, payload)
	}

	conflict := WorkerRegistration{WorkerID: "w1", ShardIndex: 0, ShardCount: 2, Capacity: 2}
	if status, payload := request(t, server, http.MethodPost, "/v1/workers/register", conflict, ""); status != http.StatusConflict {
		t.Fatalf("conflicting register: status %d body %s", status, payload)
	}

	other := WorkerRegistration{WorkerID: "w1", ShardIndex: 1, ShardCount: 2, Capacity: 2}
	if status, payload := request(t, server, http.MethodPost, "/v1/workers/register", other, ""); status != http.StatusCreated {
		t.Fatalf("register w1: status %d body %s", status, payload)
	}

	// Re-registering the same worker is an idempotent heartbeat-like refresh.
	if status, payload := request(t, server, http.MethodPost, "/v1/workers/register", registration, ""); status != http.StatusCreated {
		t.Fatalf("re-register w0: status %d body %s", status, payload)
	}

	status, payload := request(t, server, http.MethodGet, "/v1/workers", nil, "")
	if status != http.StatusOK {
		t.Fatalf("workers: status %d body %s", status, payload)
	}
	workers := decode[struct {
		Workers []Worker `json:"workers"`
	}](t, payload)
	if len(workers.Workers) != 2 {
		t.Fatalf("workers = %+v", workers.Workers)
	}
}

func TestRegisterTakesOverStaleWorker(t *testing.T) {
	store := testStore(t)
	stale := time.Now().Add(-2 * workerStaleAfter).UTC().Format(time.RFC3339Nano)
	if _, err := store.db.Exec(`
		INSERT INTO workers(worker_id, shard_index, shard_count, capacity, status, last_heartbeat)
		VALUES ('old', 0, 2, 1, 'active', ?)`, stale,
	); err != nil {
		t.Fatalf("seed stale worker: %v", err)
	}

	registration := WorkerRegistration{WorkerID: "new", ShardIndex: 0, ShardCount: 2, Capacity: 1}
	if err := store.RegisterWorker(t.Context(), registration); err != nil {
		t.Fatalf("RegisterWorker: %v", err)
	}

	workers, err := store.Workers(t.Context())
	if err != nil {
		t.Fatalf("Workers: %v", err)
	}
	statuses := map[string]string{}
	for _, worker := range workers {
		statuses[worker.WorkerID] = worker.Status
	}
	if statuses["old"] != "stalled" {
		t.Fatalf("old worker status = %q", statuses["old"])
	}
	if statuses["new"] != "active" {
		t.Fatalf("new worker status = %q", statuses["new"])
	}
}

func TestClaimOnlyInsideOwnShardWithCapacity(t *testing.T) {
	store := testStore(t)
	server := testServer(t, store, "")

	submission := ExperimentSubmission{
		ExperimentID: "exp-claim",
		ShardCount:   2,
		GroupSize:    1,
		Tasks:        balancedTasks(2, 2),
	}
	if status, payload := request(t, server, http.MethodPost, "/v1/experiments", submission, ""); status != http.StatusCreated {
		t.Fatalf("submit: status %d body %s", status, payload)
	}

	if status, payload := request(t, server, http.MethodPost, "/v1/workers/register",
		WorkerRegistration{WorkerID: "w0", ShardIndex: 0, ShardCount: 2, Capacity: 1}, ""); status != http.StatusCreated {
		t.Fatalf("register: status %d body %s", status, payload)
	}

	if status, payload := request(t, server, http.MethodPost, "/v1/shards/1/claim",
		ClaimRequest{WorkerID: "w0", Capacity: 1}, ""); status != http.StatusForbidden {
		t.Fatalf("claim foreign shard: status %d body %s", status, payload)
	}

	status, payload := request(t, server, http.MethodPost, "/v1/shards/0/claim",
		ClaimRequest{WorkerID: "w0", Capacity: 1}, "")
	if status != http.StatusOK {
		t.Fatalf("claim: status %d body %s", status, payload)
	}
	episode := decode[Episode](t, payload)
	if episode.ShardIndex != 0 || episode.Status != "running" {
		t.Fatalf("episode = %+v", episode)
	}

	if status, payload := request(t, server, http.MethodPost, "/v1/shards/0/claim",
		ClaimRequest{WorkerID: "w0", Capacity: 1}, ""); status != http.StatusNoContent {
		t.Fatalf("capacity claim: status %d body %s", status, payload)
	}

	completion := EpisodeCompletion{WorkerID: "w0", Status: "completed", Reward: 0.5}
	if status, payload := request(t, server, http.MethodPost,
		"/v1/episodes/"+episode.EpisodeID+"/complete", completion, ""); status != http.StatusOK {
		t.Fatalf("complete: status %d body %s", status, payload)
	}

	status, payload = request(t, server, http.MethodPost, "/v1/shards/0/claim",
		ClaimRequest{WorkerID: "w0", Capacity: 1}, "")
	if status != http.StatusOK {
		t.Fatalf("second claim: status %d body %s", status, payload)
	}
	second := decode[Episode](t, payload)
	if second.EpisodeID == episode.EpisodeID {
		t.Fatal("claim returned the same episode twice")
	}
}

func TestCompleteChecksOwnerAndState(t *testing.T) {
	store := testStore(t)
	server := testServer(t, store, "")

	if status, payload := request(t, server, http.MethodPost, "/v1/experiments",
		ExperimentSubmission{
			ExperimentID: "exp-owner", ShardCount: 1, GroupSize: 1,
			Tasks: []TaskSubmission{task("only")},
		}, ""); status != http.StatusCreated {
		t.Fatalf("submit: status %d body %s", status, payload)
	}
	if status, payload := request(t, server, http.MethodPost, "/v1/workers/register",
		WorkerRegistration{WorkerID: "w0", ShardIndex: 0, ShardCount: 1, Capacity: 1}, ""); status != http.StatusCreated {
		t.Fatalf("register w0: status %d body %s", status, payload)
	}
	// w1 cannot register over the active w0, so it cannot claim either.
	if status, _ := request(t, server, http.MethodPost, "/v1/shards/0/claim",
		ClaimRequest{WorkerID: "w1", Capacity: 1}, ""); status != http.StatusNotFound {
		t.Fatalf("unregistered claim: status %d", status)
	}

	status, payload := request(t, server, http.MethodPost, "/v1/shards/0/claim",
		ClaimRequest{WorkerID: "w0", Capacity: 1}, "")
	if status != http.StatusOK {
		t.Fatalf("claim: status %d body %s", status, payload)
	}
	episode := decode[Episode](t, payload)

	if status, _ := request(t, server, http.MethodPost, "/v1/episodes/"+episode.EpisodeID+"/complete",
		EpisodeCompletion{WorkerID: "w1", Status: "completed"}, ""); status != http.StatusForbidden {
		t.Fatalf("foreign complete: status %d", status)
	}
	if status, _ := request(t, server, http.MethodPost, "/v1/episodes/"+episode.EpisodeID+"/complete",
		EpisodeCompletion{WorkerID: "w0", Status: "completed", Reward: 1}, ""); status != http.StatusOK {
		t.Fatalf("complete: status %d", status)
	}
	if status, _ := request(t, server, http.MethodPost, "/v1/episodes/"+episode.EpisodeID+"/complete",
		EpisodeCompletion{WorkerID: "w0", Status: "completed", Reward: 1}, ""); status != http.StatusForbidden {
		t.Fatalf("double complete: status %d", status)
	}
	if status, _ := request(t, server, http.MethodPost, "/v1/episodes/"+episode.EpisodeID+"/complete",
		EpisodeCompletion{WorkerID: "w0", Status: "running"}, ""); status != http.StatusBadRequest {
		t.Fatalf("invalid status: status %d", status)
	}
}

func TestExperimentBecomesTerminal(t *testing.T) {
	store := testStore(t)
	server := testServer(t, store, "")

	submission := ExperimentSubmission{
		ExperimentID: "exp-terminal",
		ShardCount:   2,
		GroupSize:    1,
		Tasks:        balancedTasks(1, 2),
	}
	if status, payload := request(t, server, http.MethodPost, "/v1/experiments", submission, ""); status != http.StatusCreated {
		t.Fatalf("submit: status %d body %s", status, payload)
	}
	for _, workerID := range []string{"w0", "w1"} {
		index := 0
		if workerID == "w1" {
			index = 1
		}
		if status, payload := request(t, server, http.MethodPost, "/v1/workers/register",
			WorkerRegistration{WorkerID: workerID, ShardIndex: index, ShardCount: 2, Capacity: 1}, ""); status != http.StatusCreated {
			t.Fatalf("register %s: status %d body %s", workerID, status, payload)
		}
		base := "/v1/shards/" + string(rune('0'+index))
		for {
			status, payload := request(t, server, http.MethodPost, base+"/claim",
				ClaimRequest{WorkerID: workerID, Capacity: 1}, "")
			if status == http.StatusNoContent {
				break
			}
			if status != http.StatusOK {
				t.Fatalf("claim %s: status %d body %s", workerID, status, payload)
			}
			episode := decode[Episode](t, payload)
			if episode.ShardIndex != index {
				t.Fatalf("%s claimed shard %d", workerID, episode.ShardIndex)
			}
			if status, payload = request(t, server, http.MethodPost,
				"/v1/episodes/"+episode.EpisodeID+"/complete",
				EpisodeCompletion{WorkerID: workerID, Status: "completed", Reward: 1,
					ResultPath: "/runs/" + episode.EpisodeID + ".json"}, ""); status != http.StatusOK {
				t.Fatalf("complete: status %d body %s", status, payload)
			}
		}
	}

	status, payload := request(t, server, http.MethodGet, "/v1/experiments/exp-terminal", nil, "")
	if status != http.StatusOK {
		t.Fatalf("get: status %d body %s", status, payload)
	}
	summary := decode[ExperimentSummary](t, payload)
	if !summary.Terminal {
		t.Fatalf("summary not terminal: %+v", summary)
	}
	if summary.Statuses["completed"] != summary.Episodes {
		t.Fatalf("statuses = %v", summary.Statuses)
	}
	for shardIndex, count := range summary.ShardCounts {
		if count == 0 {
			t.Fatalf("shard %d has no episodes", shardIndex)
		}
	}
	if len(summary.Workers) != 2 {
		t.Fatalf("workers = %v", summary.Workers)
	}
	if len(summary.Results) != summary.Episodes {
		t.Fatalf("results = %d", len(summary.Results))
	}
}

func TestUnknownResourcesAndAuth(t *testing.T) {
	store := testStore(t)
	server := testServer(t, store, "secret")

	if status, _ := request(t, server, http.MethodGet, "/v1/health", nil, ""); status != http.StatusOK {
		t.Fatalf("health without token: status %d", status)
	}
	if status, _ := request(t, server, http.MethodGet, "/v1/workers", nil, ""); status != http.StatusUnauthorized {
		t.Fatalf("workers without token: status %d", status)
	}
	if status, _ := request(t, server, http.MethodGet, "/v1/workers", nil, "wrong"); status != http.StatusUnauthorized {
		t.Fatalf("workers with wrong token: status %d", status)
	}
	if status, _ := request(t, server, http.MethodGet, "/v1/workers", nil, "secret"); status != http.StatusOK {
		t.Fatalf("workers with token: status %d", status)
	}

	if status, _ := request(t, server, http.MethodGet, "/v1/experiments/missing", nil, "secret"); status != http.StatusNotFound {
		t.Fatalf("missing experiment: status %d", status)
	}
	if status, _ := request(t, server, http.MethodPost, "/v1/workers/heartbeat",
		WorkerRegistration{WorkerID: "nobody", Capacity: 1}, "secret"); status != http.StatusNotFound {
		t.Fatalf("heartbeat unknown: status %d", status)
	}
	if status, _ := request(t, server, http.MethodPost, "/v1/shards/x/claim",
		ClaimRequest{WorkerID: "w0", Capacity: 1}, "secret"); status != http.StatusBadRequest {
		t.Fatalf("bad shard index: status %d", status)
	}
}

func TestEpisodeIDsAreDeterministic(t *testing.T) {
	first := episodeID("exp", "task", 3)
	if second := episodeID("exp", "task", 3); first != second {
		t.Fatalf("%s != %s", first, second)
	}
	if episodeID("exp", "task", 2) == first {
		t.Fatal("different samples share an episode id")
	}
}
