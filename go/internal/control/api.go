package control

import (
	"crypto/subtle"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
)

const maxBodyBytes = 8 << 20

// API serves the control plane over HTTP.
type API struct {
	store  *Store
	token  string
	logger *slog.Logger
}

// NewAPI builds an HTTP API. An empty token disables authentication.
func NewAPI(store *Store, token string, logger *slog.Logger) *API {
	if logger == nil {
		logger = slog.Default()
	}
	return &API{store: store, token: token, logger: logger}
}

// Routes returns the mux for the control plane.
func (a *API) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/health", a.handleHealth)
	mux.HandleFunc("GET /v1/workers", a.handleWorkers)
	mux.HandleFunc("POST /v1/workers/register", a.handleRegister)
	mux.HandleFunc("POST /v1/workers/heartbeat", a.handleHeartbeat)
	mux.HandleFunc("POST /v1/experiments", a.handleSubmitExperiment)
	mux.HandleFunc("GET /v1/experiments/{id}", a.handleGetExperiment)
	mux.HandleFunc("POST /v1/shards/{index}/claim", a.handleClaim)
	mux.HandleFunc("POST /v1/episodes/{id}/complete", a.handleComplete)
	return a.authenticate(mux)
}

func (a *API) authenticate(next http.Handler) http.Handler {
	if a.token == "" {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/health" || a.validToken(r) {
			next.ServeHTTP(w, r)
			return
		}
		writeError(w, http.StatusUnauthorized, "unauthorized")
	})
}

func (a *API) validToken(r *http.Request) bool {
	header := r.Header.Get("Authorization")
	token, ok := strings.CutPrefix(header, "Bearer ")
	if !ok {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(token), []byte(a.token)) == 1
}

func (a *API) handleHealth(w http.ResponseWriter, r *http.Request) {
	if err := a.store.Ping(r.Context()); err != nil {
		a.fail(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (a *API) handleWorkers(w http.ResponseWriter, r *http.Request) {
	workers, err := a.store.Workers(r.Context())
	if err != nil {
		a.fail(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"workers": workers})
}

func (a *API) handleRegister(w http.ResponseWriter, r *http.Request) {
	var registration WorkerRegistration
	if err := decodeJSON(r, &registration); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := a.store.RegisterWorker(r.Context(), registration); err != nil {
		a.fail(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, map[string]string{"status": "registered"})
}

func (a *API) handleHeartbeat(w http.ResponseWriter, r *http.Request) {
	var registration WorkerRegistration
	if err := decodeJSON(r, &registration); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := a.store.Heartbeat(r.Context(), registration); err != nil {
		a.fail(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (a *API) handleSubmitExperiment(w http.ResponseWriter, r *http.Request) {
	var submission ExperimentSubmission
	if err := decodeJSON(r, &submission); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	count, err := a.store.SubmitExperiment(r.Context(), submission)
	if err != nil {
		a.fail(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{
		"experiment_id": submission.ExperimentID,
		"episodes":      count,
	})
}

func (a *API) handleGetExperiment(w http.ResponseWriter, r *http.Request) {
	summary, err := a.store.Experiment(r.Context(), r.PathValue("id"))
	if err != nil {
		a.fail(w, err)
		return
	}
	writeJSON(w, http.StatusOK, summary)
}

func (a *API) handleClaim(w http.ResponseWriter, r *http.Request) {
	index, err := strconv.Atoi(r.PathValue("index"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "shard index must be an integer")
		return
	}
	var request ClaimRequest
	if err = decodeJSON(r, &request); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	request.ShardIndex = index
	episode, err := a.store.Claim(r.Context(), request)
	if err != nil {
		a.fail(w, err)
		return
	}
	if episode == nil {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	writeJSON(w, http.StatusOK, episode)
}

func (a *API) handleComplete(w http.ResponseWriter, r *http.Request) {
	var completion EpisodeCompletion
	if err := decodeJSON(r, &completion); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := a.store.Complete(r.Context(), r.PathValue("id"), completion); err != nil {
		a.fail(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (a *API) fail(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, ErrValidation):
		writeError(w, http.StatusBadRequest, err.Error())
	case errors.Is(err, ErrNotFound):
		writeError(w, http.StatusNotFound, err.Error())
	case errors.Is(err, ErrNotOwner):
		writeError(w, http.StatusForbidden, err.Error())
	case errors.Is(err, ErrConflict),
		errors.Is(err, ErrShardOwned),
		errors.Is(err, ErrInvalidState):
		writeError(w, http.StatusConflict, err.Error())
	default:
		a.logger.Error("control plane request failed", "error", err)
		writeError(w, http.StatusInternalServerError, "internal error")
	}
}

func decodeJSON(r *http.Request, target any) error {
	defer r.Body.Close()
	decoder := json.NewDecoder(http.MaxBytesReader(nil, r.Body, maxBodyBytes))
	if err := decoder.Decode(target); err != nil {
		return errors.New("invalid JSON body")
	}
	return nil
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]string{"error": message})
}
