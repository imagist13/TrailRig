package worker

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/trailrig/trailrig/go/internal/control"
)

const maxResponseBytes = 8 << 20

// errNoContent reports an empty 204, which for a claim means "no work".
var errNoContent = errors.New("no content")

type httpStatusError struct {
	Status  int
	Message string
}

func (e *httpStatusError) Error() string {
	if e.Message == "" {
		return fmt.Sprintf("request failed with status %d", e.Status)
	}
	return fmt.Sprintf("request failed with status %d: %s", e.Status, e.Message)
}

func isStatus(err error, status int) bool {
	var statusErr *httpStatusError
	return errors.As(err, &statusErr) && statusErr.Status == status
}

func isUnavailable(err error) bool {
	if err == nil {
		return false
	}
	var statusErr *httpStatusError
	if errors.As(err, &statusErr) {
		return statusErr.Status >= 500
	}
	return true
}

type httpClient struct {
	baseURL string
	token   string
	client  *http.Client
}

func newHTTPClient(baseURL, token string) *httpClient {
	return &httpClient{
		baseURL: strings.TrimRight(baseURL, "/"),
		token:   token,
		client:  &http.Client{},
	}
}

func (c *httpClient) post(ctx context.Context, path string, payload, target any) error {
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+path, bytes.NewReader(data))
	if err != nil {
		return err
	}
	request.Header.Set("Content-Type", "application/json")
	if c.token != "" {
		request.Header.Set("Authorization", "Bearer "+c.token)
	}
	response, err := c.client.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	body, err := io.ReadAll(io.LimitReader(response.Body, maxResponseBytes))
	if err != nil {
		return err
	}
	if response.StatusCode == http.StatusNoContent {
		return errNoContent
	}
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		return &httpStatusError{
			Status:  response.StatusCode,
			Message: strings.TrimSpace(string(body)),
		}
	}
	if target == nil || len(bytes.TrimSpace(body)) == 0 {
		return nil
	}
	if err = json.Unmarshal(body, target); err != nil {
		return fmt.Errorf("decode response: %w", err)
	}
	return nil
}

// ControlClient talks to the Go control plane.
type ControlClient struct {
	http *httpClient
}

func NewControlClient(baseURL, token string) *ControlClient {
	return &ControlClient{http: newHTTPClient(baseURL, token)}
}

func (c *ControlClient) Register(ctx context.Context, registration control.WorkerRegistration) error {
	return c.http.post(ctx, "/v1/workers/register", registration, nil)
}

func (c *ControlClient) Heartbeat(ctx context.Context, registration control.WorkerRegistration) error {
	return c.http.post(ctx, "/v1/workers/heartbeat", registration, nil)
}

func (c *ControlClient) Claim(
	ctx context.Context,
	workerID string,
	shardIndex, capacity int,
) (*control.Episode, error) {
	var episode control.Episode
	err := c.http.post(
		ctx,
		fmt.Sprintf("/v1/shards/%d/claim", shardIndex),
		control.ClaimRequest{WorkerID: workerID, ShardIndex: shardIndex, Capacity: capacity},
		&episode,
	)
	if errors.Is(err, errNoContent) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if episode.EpisodeID == "" {
		return nil, errors.New("control plane returned an empty episode")
	}
	return &episode, nil
}

func (c *ControlClient) Complete(
	ctx context.Context,
	episodeID string,
	completion control.EpisodeCompletion,
) error {
	return c.http.post(ctx, "/v1/episodes/"+url.PathEscape(episodeID)+"/complete", completion, nil)
}

// AgentClient talks to the Python agent sidecar.
type AgentClient struct {
	http *httpClient
}

func NewAgentClient(baseURL, token string) *AgentClient {
	return &AgentClient{http: newHTTPClient(baseURL, token)}
}

func (c *AgentClient) Begin(ctx context.Context, request BeginRequest) (BeginResponse, error) {
	var response BeginResponse
	if err := c.http.post(ctx, "/v1/sessions", request, &response); err != nil {
		return BeginResponse{}, err
	}
	if response.SessionID == "" {
		return BeginResponse{}, errors.New("agent returned an empty session id")
	}
	if err := response.Plan.validate(); err != nil {
		return BeginResponse{}, err
	}
	return response, nil
}

func (c *AgentClient) Finish(
	ctx context.Context,
	sessionID string,
	request FinishRequest,
) (FinishResponse, error) {
	var response FinishResponse
	path := "/v1/sessions/" + url.PathEscape(sessionID) + "/finish"
	if err := c.http.post(ctx, path, request, &response); err != nil {
		return FinishResponse{}, err
	}
	return response, nil
}

func (c *AgentClient) Abort(
	ctx context.Context,
	sessionID, reason string,
) (FinishResponse, error) {
	var response FinishResponse
	path := "/v1/sessions/" + url.PathEscape(sessionID) + "/abort"
	if err := c.http.post(ctx, path, map[string]string{"error": reason}, &response); err != nil {
		return FinishResponse{}, err
	}
	return response, nil
}
