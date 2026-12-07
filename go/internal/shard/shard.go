// Package shard implements TrailRig's static task-to-worker partition.
//
// A shard owns a stable subset of tasks. Every sample of a task lands in the
// same shard, so a worker can finish a GRPO group without talking to peers.
package shard

import (
	"hash/fnv"
)

// Index returns the shard for a task id.
func Index(taskID string, count int) int {
	if count <= 0 {
		panic("shard count must be positive")
	}
	hash := fnv.New32a()
	_, _ = hash.Write([]byte(taskID))
	return int(hash.Sum32() % uint32(count))
}

// Split assigns task ids to shards. The returned slice always has count
// entries; order follows the input within each shard.
func Split(taskIDs []string, count int) [][]string {
	if count <= 0 {
		panic("shard count must be positive")
	}
	shards := make([][]string, count)
	for _, taskID := range taskIDs {
		index := Index(taskID, count)
		shards[index] = append(shards[index], taskID)
	}
	return shards
}
