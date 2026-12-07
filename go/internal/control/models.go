// Package control implements the TrailRig static-shard control plane.
package control

import (
	"encoding/json"
	"errors"
)

var (
	ErrValidation   = errors.New("validation failed")
	ErrNotFound     = errors.New("not found")
	ErrConflict     = errors.New("conflict")
	ErrShardOwned   = errors.New("shard already has an active worker")
	ErrNotOwner     = errors.New("episode is not owned by this worker")
	ErrInvalidState = errors.New("invalid episode state")
)

// TaskSubmission is one task expanded into group_size episodes.
type TaskSubmission struct {
	TaskID  string          `json:"task_id"`
	GroupID string          `json:"group_id"`
	Task    json.RawMessage `json:"task"`
}

// ExperimentSubmission creates a new sharded experiment.
type ExperimentSubmission struct {
	ExperimentID string           `json:"experiment_id"`
	ShardCount   int              `json:"shard_count"`
	GroupSize    int              `json:"group_size"`
	Tasks        []TaskSubmission `json:"tasks"`
}

// Episode is a single sampled harness run.
type Episode struct {
	EpisodeID    string          `json:"episode_id"`
	ExperimentID string          `json:"experiment_id"`
	TaskID       string          `json:"task_id"`
	GroupID      string          `json:"group_id"`
	SampleIndex  int             `json:"sample_index"`
	ShardIndex   int             `json:"shard_index"`
	Task         json.RawMessage `json:"task"`
	Status       string          `json:"status"`
}

// EpisodeResult is the small completion record kept by the control plane.
type EpisodeResult struct {
	EpisodeID   string  `json:"episode_id"`
	TaskID      string  `json:"task_id"`
	GroupID     string  `json:"group_id"`
	SampleIndex int     `json:"sample_index"`
	ShardIndex  int     `json:"shard_index"`
	Status      string  `json:"status"`
	Reward      float64 `json:"reward"`
	ResultPath  string  `json:"result_path,omitempty"`
	Error       string  `json:"error,omitempty"`
}

// ExperimentSummary is returned by GET /v1/experiments/{id}.
type ExperimentSummary struct {
	ExperimentID string          `json:"experiment_id"`
	ShardCount   int             `json:"shard_count"`
	Episodes     int             `json:"episodes"`
	Statuses     map[string]int  `json:"statuses"`
	ShardCounts  map[int]int     `json:"shard_counts"`
	Workers      []string        `json:"workers"`
	Terminal     bool            `json:"terminal"`
	Results      []EpisodeResult `json:"results"`
}

// WorkerRegistration claims a static shard for a worker.
type WorkerRegistration struct {
	WorkerID   string `json:"worker_id"`
	ShardIndex int    `json:"shard_index"`
	ShardCount int    `json:"shard_count"`
	Capacity   int    `json:"capacity"`
}

// ClaimRequest asks for work inside the worker's own shard.
type ClaimRequest struct {
	WorkerID   string `json:"worker_id"`
	ShardIndex int    `json:"shard_index"`
	Capacity   int    `json:"capacity"`
}

// EpisodeCompletion reports the outcome of a leased episode.
type EpisodeCompletion struct {
	WorkerID   string  `json:"worker_id"`
	Status     string  `json:"status"`
	Reward     float64 `json:"reward"`
	ResultPath string  `json:"result_path"`
	Error      string  `json:"error,omitempty"`
}

// Worker is the public view of a registered shard owner.
type Worker struct {
	WorkerID      string `json:"worker_id"`
	ShardIndex    int    `json:"shard_index"`
	ShardCount    int    `json:"shard_count"`
	Capacity      int    `json:"capacity"`
	Status        string `json:"status"`
	LastHeartbeat string `json:"last_heartbeat"`
}
