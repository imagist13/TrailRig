package control

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/trailrig/trailrig/go/internal/shard"

	_ "modernc.org/sqlite"
)

const workerStaleAfter = 90 * time.Second

// Store is the SQLite-backed experiment, episode, and worker registry.
type Store struct {
	db *sql.DB
}

// OpenStore opens or creates the control-plane database.
func OpenStore(path string) (*Store, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	store := &Store{db: db}
	if err := store.initialize(); err != nil {
		_ = db.Close()
		return nil, err
	}
	return store, nil
}

// Close releases the database handle.
func (s *Store) Close() error {
	return s.db.Close()
}

func (s *Store) initialize() error {
	if _, err := s.db.Exec(`
		PRAGMA busy_timeout=5000;
		PRAGMA journal_mode=WAL;
		PRAGMA foreign_keys=ON;
	`); err != nil {
		return err
	}
	_, err := s.db.Exec(`
		CREATE TABLE IF NOT EXISTS experiments (
			experiment_id TEXT PRIMARY KEY,
			shard_count INTEGER NOT NULL,
			created_at TEXT NOT NULL
		);
		CREATE TABLE IF NOT EXISTS episodes (
			episode_id TEXT PRIMARY KEY,
			experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
			task_id TEXT NOT NULL,
			group_id TEXT NOT NULL,
			sample_index INTEGER NOT NULL,
			shard_index INTEGER NOT NULL,
			task_json TEXT NOT NULL,
			status TEXT NOT NULL DEFAULT 'pending',
			worker_id TEXT,
			reward REAL NOT NULL DEFAULT 0,
			result_path TEXT,
			error TEXT,
			created_at TEXT NOT NULL,
			updated_at TEXT NOT NULL
		);
		CREATE INDEX IF NOT EXISTS idx_episodes_shard_status
			ON episodes(shard_index, status, created_at);
		CREATE INDEX IF NOT EXISTS idx_episodes_experiment
			ON episodes(experiment_id);
		CREATE INDEX IF NOT EXISTS idx_episodes_worker_status
			ON episodes(worker_id, status);
		CREATE TABLE IF NOT EXISTS workers (
			worker_id TEXT PRIMARY KEY,
			shard_index INTEGER NOT NULL,
			shard_count INTEGER NOT NULL,
			capacity INTEGER NOT NULL,
			status TEXT NOT NULL DEFAULT 'active',
			last_heartbeat TEXT NOT NULL
		);
		CREATE INDEX IF NOT EXISTS idx_workers_shard
			ON workers(shard_index, status);
	`)
	return err
}

func now() string {
	return time.Now().UTC().Format(time.RFC3339Nano)
}

// SubmitExperiment validates and expands tasks into a static-shard episode queue.
func (s *Store) SubmitExperiment(ctx context.Context, submission ExperimentSubmission) (int, error) {
	if submission.ExperimentID == "" {
		return 0, fmt.Errorf("%w: experiment_id is required", ErrValidation)
	}
	if submission.ShardCount <= 0 {
		return 0, fmt.Errorf("%w: shard_count must be positive", ErrValidation)
	}
	if submission.GroupSize <= 0 {
		return 0, fmt.Errorf("%w: group_size must be positive", ErrValidation)
	}
	if len(submission.Tasks) == 0 {
		return 0, fmt.Errorf("%w: tasks must not be empty", ErrValidation)
	}
	seen := make(map[string]struct{}, len(submission.Tasks))
	for _, task := range submission.Tasks {
		if task.TaskID == "" {
			return 0, fmt.Errorf("%w: task_id is required", ErrValidation)
		}
		if !json.Valid(task.Task) {
			return 0, fmt.Errorf("%w: task %s is not valid JSON", ErrValidation, task.TaskID)
		}
		if _, ok := seen[task.TaskID]; ok {
			return 0, fmt.Errorf("%w: duplicate task %s", ErrValidation, task.TaskID)
		}
		seen[task.TaskID] = struct{}{}
	}

	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer func() { _ = tx.Rollback() }()

	var exists int
	err = tx.QueryRowContext(ctx,
		"SELECT 1 FROM experiments WHERE experiment_id=?", submission.ExperimentID,
	).Scan(&exists)
	if err == nil {
		return 0, fmt.Errorf("%w: experiment %s already exists", ErrConflict, submission.ExperimentID)
	}
	if err != sql.ErrNoRows {
		return 0, err
	}

	created := now()
	if _, err = tx.ExecContext(ctx,
		"INSERT INTO experiments(experiment_id, shard_count, created_at) VALUES (?, ?, ?)",
		submission.ExperimentID, submission.ShardCount, created,
	); err != nil {
		return 0, err
	}

	total := 0
	for _, task := range submission.Tasks {
		groupID := task.GroupID
		if groupID == "" {
			groupID = task.TaskID
		}
		index := shard.Index(task.TaskID, submission.ShardCount)
		for sample := range submission.GroupSize {
			episodeID := episodeID(submission.ExperimentID, task.TaskID, sample)
			if _, err = tx.ExecContext(ctx, `
				INSERT INTO episodes(
					episode_id, experiment_id, task_id, group_id, sample_index,
					shard_index, task_json, status, created_at, updated_at
				) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)`,
				episodeID, submission.ExperimentID, task.TaskID, groupID, sample,
				index, string(task.Task), created, created,
			); err != nil {
				return 0, err
			}
			total++
		}
	}
	return total, tx.Commit()
}

func episodeID(experimentID, taskID string, sample int) string {
	sum := sha256.Sum256([]byte(fmt.Sprintf("%s\x00%s\x00%d", experimentID, taskID, sample)))
	return "ep-" + hex.EncodeToString(sum[:12])
}

// RegisterWorker claims a static shard. A fresh owner makes the registration a conflict.
func (s *Store) RegisterWorker(ctx context.Context, registration WorkerRegistration) error {
	if registration.WorkerID == "" {
		return fmt.Errorf("%w: worker_id is required", ErrValidation)
	}
	if registration.ShardCount <= 0 || registration.ShardIndex < 0 ||
		registration.ShardIndex >= registration.ShardCount {
		return fmt.Errorf("%w: shard index out of range", ErrValidation)
	}
	if registration.Capacity <= 0 {
		return fmt.Errorf("%w: capacity must be positive", ErrValidation)
	}

	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	stamp := now()
	var owner string
	var heartbeat string
	err = tx.QueryRowContext(ctx, `
		SELECT worker_id, last_heartbeat FROM workers
		WHERE shard_index=? AND status='active' AND worker_id<>?`,
		registration.ShardIndex, registration.WorkerID,
	).Scan(&owner, &heartbeat)
	if err == nil {
		last, parseErr := time.Parse(time.RFC3339Nano, heartbeat)
		if parseErr == nil && time.Since(last) < workerStaleAfter {
			return fmt.Errorf("%w: shard %d is owned by %s",
				ErrShardOwned, registration.ShardIndex, owner)
		}
		if _, err = tx.ExecContext(ctx, `
			UPDATE workers SET status='stalled', last_heartbeat=?
			WHERE shard_index=? AND status='active' AND worker_id<>?`,
			stamp, registration.ShardIndex, registration.WorkerID,
		); err != nil {
			return err
		}
	} else if err != sql.ErrNoRows {
		return err
	}

	if _, err = tx.ExecContext(ctx, `
		INSERT INTO workers(worker_id, shard_index, shard_count, capacity, status, last_heartbeat)
		VALUES (?, ?, ?, ?, 'active', ?)
		ON CONFLICT(worker_id) DO UPDATE SET
			shard_index=excluded.shard_index,
			shard_count=excluded.shard_count,
			capacity=excluded.capacity,
			status='active',
			last_heartbeat=excluded.last_heartbeat`,
		registration.WorkerID, registration.ShardIndex,
		registration.ShardCount, registration.Capacity, stamp,
	); err != nil {
		return err
	}
	return tx.Commit()
}

// Heartbeat refreshes a registered worker.
func (s *Store) Heartbeat(ctx context.Context, registration WorkerRegistration) error {
	if registration.WorkerID == "" {
		return fmt.Errorf("%w: worker_id is required", ErrValidation)
	}
	if registration.Capacity <= 0 {
		return fmt.Errorf("%w: capacity must be positive", ErrValidation)
	}
	result, err := s.db.ExecContext(ctx, `
		UPDATE workers SET capacity=?, last_heartbeat=?
		WHERE worker_id=?`,
		registration.Capacity, now(), registration.WorkerID,
	)
	if err != nil {
		return err
	}
	affected, err := result.RowsAffected()
	if err != nil {
		return err
	}
	if affected == 0 {
		return fmt.Errorf("%w: worker %s is not registered", ErrNotFound, registration.WorkerID)
	}
	return nil
}

// Claim returns the next pending episode inside the worker's own shard.
func (s *Store) Claim(ctx context.Context, request ClaimRequest) (*Episode, error) {
	if request.WorkerID == "" {
		return nil, fmt.Errorf("%w: worker_id is required", ErrValidation)
	}
	if request.Capacity <= 0 {
		return nil, fmt.Errorf("%w: capacity must be positive", ErrValidation)
	}

	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = tx.Rollback() }()

	var shardIndex, registeredShardCount, workerCapacity int
	err = tx.QueryRowContext(ctx, `
		SELECT shard_index, shard_count, capacity FROM workers
		WHERE worker_id=? AND status='active'`, request.WorkerID,
	).Scan(&shardIndex, &registeredShardCount, &workerCapacity)
	if err == sql.ErrNoRows {
		return nil, fmt.Errorf("%w: worker %s is not registered", ErrNotFound, request.WorkerID)
	}
	if err != nil {
		return nil, err
	}
	if request.ShardIndex != shardIndex {
		return nil, fmt.Errorf("%w: worker %s owns shard %d, not %d",
			ErrNotOwner, request.WorkerID, shardIndex, request.ShardIndex)
	}

	var running int
	if err = tx.QueryRowContext(ctx, `
		SELECT COUNT(*) FROM episodes WHERE worker_id=? AND status='running'`,
		request.WorkerID,
	).Scan(&running); err != nil {
		return nil, err
	}
	effective := min(request.Capacity, workerCapacity)
	if running >= effective {
		return nil, tx.Commit()
	}

	var episode Episode
	var taskJSON string
	err = tx.QueryRowContext(ctx, `
		SELECT episode_id, experiment_id, task_id, group_id, sample_index,
		       shard_index, task_json
		FROM episodes
		WHERE shard_index=? AND status='pending'
		ORDER BY created_at, rowid
		LIMIT 1`, shardIndex,
	).Scan(
		&episode.EpisodeID, &episode.ExperimentID, &episode.TaskID,
		&episode.GroupID, &episode.SampleIndex, &episode.ShardIndex, &taskJSON,
	)
	if err == sql.ErrNoRows {
		return nil, tx.Commit()
	}
	if err != nil {
		return nil, err
	}
	if _, err = tx.ExecContext(ctx, `
		UPDATE episodes SET status='running', worker_id=?, updated_at=?
		WHERE episode_id=? AND status='pending'`,
		request.WorkerID, now(), episode.EpisodeID,
	); err != nil {
		return nil, err
	}
	episode.Task = json.RawMessage(taskJSON)
	episode.Status = "running"
	return &episode, tx.Commit()
}

// Complete records a leased episode's outcome.
func (s *Store) Complete(ctx context.Context, episodeID string, completion EpisodeCompletion) error {
	if completion.Status != "completed" && completion.Status != "failed" {
		return fmt.Errorf("%w: status must be completed or failed", ErrValidation)
	}
	result, err := s.db.ExecContext(ctx, `
		UPDATE episodes
		SET status=?, reward=?, result_path=?, error=?, updated_at=?
		WHERE episode_id=? AND worker_id=? AND status='running'`,
		completion.Status, completion.Reward, nullable(completion.ResultPath),
		nullable(completion.Error), now(), episodeID, completion.WorkerID,
	)
	if err != nil {
		return err
	}
	affected, err := result.RowsAffected()
	if err != nil {
		return err
	}
	if affected == 0 {
		return fmt.Errorf("%w: episode %s is not running under worker %s",
			ErrNotOwner, episodeID, completion.WorkerID)
	}
	return nil
}

func nullable(value string) any {
	if value == "" {
		return nil
	}
	return value
}

// Experiment summarizes one experiment.
func (s *Store) Experiment(ctx context.Context, experimentID string) (ExperimentSummary, error) {
	var shardCount int
	err := s.db.QueryRowContext(ctx,
		"SELECT shard_count FROM experiments WHERE experiment_id=?", experimentID,
	).Scan(&shardCount)
	if err == sql.ErrNoRows {
		return ExperimentSummary{}, fmt.Errorf("%w: experiment %s", ErrNotFound, experimentID)
	}
	if err != nil {
		return ExperimentSummary{}, err
	}

	rows, err := s.db.QueryContext(ctx, `
		SELECT episode_id, task_id, group_id, sample_index, shard_index,
		       status, reward, COALESCE(result_path, ''), COALESCE(error, ''),
		       COALESCE(worker_id, '')
		FROM episodes WHERE experiment_id=? ORDER BY created_at, rowid`, experimentID)
	if err != nil {
		return ExperimentSummary{}, err
	}
	defer rows.Close()

	summary := ExperimentSummary{
		ExperimentID: experimentID,
		ShardCount:   shardCount,
		Statuses:     map[string]int{},
		ShardCounts:  map[int]int{},
		Workers:      []string{},
		Results:      []EpisodeResult{},
	}
	workers := map[string]struct{}{}
	terminal := true
	for rows.Next() {
		var result EpisodeResult
		var workerID string
		if err = rows.Scan(
			&result.EpisodeID, &result.TaskID, &result.GroupID, &result.SampleIndex,
			&result.ShardIndex, &result.Status, &result.Reward, &result.ResultPath,
			&result.Error, &workerID,
		); err != nil {
			return ExperimentSummary{}, err
		}
		summary.Episodes++
		summary.Statuses[result.Status]++
		summary.ShardCounts[result.ShardIndex]++
		if workerID != "" {
			workers[workerID] = struct{}{}
		}
		if result.Status != "completed" && result.Status != "failed" {
			terminal = false
		}
		summary.Results = append(summary.Results, result)
	}
	if err = rows.Err(); err != nil {
		return ExperimentSummary{}, err
	}
	for workerID := range workers {
		summary.Workers = append(summary.Workers, workerID)
	}
	sort.Strings(summary.Workers)
	summary.Terminal = summary.Episodes > 0 && terminal
	return summary, nil
}

// Workers lists registered shard owners.
func (s *Store) Workers(ctx context.Context) ([]Worker, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT worker_id, shard_index, shard_count, capacity, status, last_heartbeat
		FROM workers ORDER BY shard_index, worker_id`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	workers := []Worker{}
	for rows.Next() {
		var worker Worker
		if err = rows.Scan(
			&worker.WorkerID, &worker.ShardIndex, &worker.ShardCount,
			&worker.Capacity, &worker.Status, &worker.LastHeartbeat,
		); err != nil {
			return nil, err
		}
		workers = append(workers, worker)
	}
	return workers, rows.Err()
}

// Ping checks the database.
func (s *Store) Ping(ctx context.Context) error {
	return s.db.PingContext(ctx)
}
