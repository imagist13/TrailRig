package shard

import (
	"reflect"
	"testing"
)

func TestIndexIsStableAndInRange(t *testing.T) {
	for _, taskID := range []string{"a", "external-counter-001", "", "任务-1"} {
		first := Index(taskID, 7)
		if first < 0 || first >= 7 {
			t.Fatalf("Index(%q, 7) = %d, out of range", taskID, first)
		}
		for range 20 {
			if got := Index(taskID, 7); got != first {
				t.Fatalf("Index(%q, 7) changed: %d != %d", taskID, got, first)
			}
		}
	}
}

func TestIndexSeparatesTaskIDs(t *testing.T) {
	seen := map[int]bool{}
	for i := range 64 {
		seen[Index(string(rune('a'+i%26))+string(rune('0'+i/26)), 4)] = true
	}
	if len(seen) < 2 {
		t.Fatalf("expected task ids to spread across shards, got %v", seen)
	}
}

func TestSplitKeepsEveryTaskExactlyOnce(t *testing.T) {
	taskIDs := []string{"t1", "t2", "t3", "t4", "t5", "t6"}
	shards := Split(taskIDs, 3)
	if len(shards) != 3 {
		t.Fatalf("got %d shards, want 3", len(shards))
	}
	counts := map[string]int{}
	for _, shard := range shards {
		for _, taskID := range shard {
			counts[taskID]++
		}
	}
	if len(counts) != len(taskIDs) {
		t.Fatalf("got %d distinct tasks, want %d", len(counts), len(taskIDs))
	}
	for _, taskID := range taskIDs {
		if counts[taskID] != 1 {
			t.Fatalf("task %s appeared %d times", taskID, counts[taskID])
		}
	}
}

func TestSplitOrderWithinShard(t *testing.T) {
	taskIDs := []string{"alpha", "beta", "gamma", "delta"}
	shards := Split(taskIDs, 2)
	for index, group := range shards {
		for _, taskID := range group {
			if Index(taskID, 2) != index {
				t.Fatalf("task %s landed in shard %d", taskID, index)
			}
		}
	}
	if !reflect.DeepEqual(shards, Split(taskIDs, 2)) {
		t.Fatal("Split is not deterministic")
	}
}

func TestIndexPanicsOnNonPositiveCount(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("Index did not panic for zero shard count")
		}
	}()
	Index("task", 0)
}
