package kvtier

import (
	"sort"
)

// QueueKind identifies which S3-FIFO sub-queue holds an entry.
type QueueKind string

const (
	QueueSmall QueueKind = "small"
	QueueMain  QueueKind = "main"
	QueueGhost QueueKind = "ghost"
)

// S3Entry tracks scan-resistant S3-FIFO metadata for a cached KV block or prefix snapshot.
type S3Entry struct {
	Key                 string    `json:"key"`
	ParentKey           string    `json:"parent_key,omitempty"`
	Tier                Tier      `json:"tier"`
	SizeBytes           int64     `json:"size_bytes"`
	CostUnits           int       `json:"cost_units"`
	DirectSavingJoules  float64   `json:"direct_saving_joules"`
	Queue               QueueKind `json:"queue"`
	Freq                uint8     `json:"freq"` // 2-bit saturating counter [0..3]
	Pinned              bool      `json:"pinned"`
	InsertOrder         uint64    `json:"insert_order"`
}

// S3FIFOTreePolicy combines scan-resistant S3-FIFO candidate nomination with ancestor-closed,
// non-double-counted marginal-Joules prefix-tree eviction across L0/L1/L2.
type S3FIFOTreePolicy struct {
	CapacityBytes int64
	SmallCapBytes int64
	GhostCapCount int

	seq       uint64
	usedBytes int64
	smallUsed int64
	small     []string
	main      []string
	ghost     []string
	ghostSet  map[string]bool
	entries   map[string]*S3Entry
}

// NewS3FIFOTreePolicy creates a scan-resistant S3-FIFO policy (~10% Small, ~90% Main, bounded Ghost ring).
func NewS3FIFOTreePolicy(capacityBytes int64, ghostCapCount int) *S3FIFOTreePolicy {
	if capacityBytes < 1 {
		capacityBytes = 1
	}
	smallCap := capacityBytes / 10
	if smallCap < 1 {
		smallCap = 1
	}
	if ghostCapCount <= 0 {
		ghostCapCount = 1024
	}
	return &S3FIFOTreePolicy{
		CapacityBytes: capacityBytes,
		SmallCapBytes: smallCap,
		GhostCapCount: ghostCapCount,
		ghostSet:      make(map[string]bool),
		entries:       make(map[string]*S3Entry),
	}
}

// RecordHit increments the 2-bit saturating frequency counter on a resident entry.
func (p *S3FIFOTreePolicy) RecordHit(key string) bool {
	e, ok := p.entries[key]
	if !ok {
		return false
	}
	if e.Freq < 3 {
		e.Freq++
	}
	return true
}

// Admit inserts or updates an entry, routing Ghost-ring hits directly into Main and evicting if over capacity.
func (p *S3FIFOTreePolicy) Admit(entry S3Entry, l0PinnedSet map[string]bool) (evicted []string) {
	if entry.SizeBytes <= 0 {
		entry.SizeBytes = 1
	}
	if entry.CostUnits <= 0 {
		entry.CostUnits = 1
	}
	if existing, ok := p.entries[entry.Key]; ok {
		if existing.Freq < 3 {
			existing.Freq++
		}
		existing.DirectSavingJoules = entry.DirectSavingJoules
		existing.Pinned = entry.Pinned
		return nil
	}

	p.seq++
	e := entry
	e.InsertOrder = p.seq
	e.Freq = 0

	if p.ghostSet[e.Key] {
		delete(p.ghostSet, e.Key)
		e.Queue = QueueMain
		p.main = append(p.main, e.Key)
	} else {
		e.Queue = QueueSmall
		p.small = append(p.small, e.Key)
		p.smallUsed += e.SizeBytes
	}
	p.entries[e.Key] = &e
	p.usedBytes += e.SizeBytes

	// Drain Small queue promotions/ghost-evictions only when total capacity is exceeded
	// or multiple items compete in Small (never self-evicting a newly admitted item into an empty cache).
	for (p.usedBytes > p.CapacityBytes || (p.smallUsed > p.SmallCapBytes && len(p.small) > 1)) && len(p.small) > 0 {
		if p.usedBytes <= p.CapacityBytes && len(p.small) <= 1 {
			break
		}
		headKey := p.small[0]
		p.small = p.small[1:]
		he, ok := p.entries[headKey]
		if !ok {
			continue
		}
		p.smallUsed -= he.SizeBytes
		if he.Freq > 0 || he.Pinned || p.hasResidentChild(headKey) {
			he.Queue = QueueMain
			if he.Freq > 0 {
				he.Freq--
			}
			p.main = append(p.main, headKey)
		} else {
			p.removeEntryToGhost(headKey)
			evicted = append(evicted, headKey)
		}
	}

	// If total usedBytes still exceeds CapacityBytes, nominate S3-FIFO tail candidates and solve
	// ancestor-closed marginal-Joules retention so neither parent+child nor L0+L1 duplicates are mispriced.
	for p.usedBytes > p.CapacityBytes {
		victim := p.selectLowestMarginalVictim(l0PinnedSet)
		if victim == "" {
			break
		}
		p.removeEntryToGhost(victim)
		evicted = append(evicted, victim)
	}
	return evicted
}

func (p *S3FIFOTreePolicy) hasResidentChild(parentKey string) bool {
	for _, e := range p.entries {
		if e.ParentKey == parentKey {
			return true
		}
	}
	return false
}

func (p *S3FIFOTreePolicy) removeEntryToGhost(key string) {
	e, ok := p.entries[key]
	if !ok {
		return
	}
	if e.Queue == QueueSmall {
		p.smallUsed -= e.SizeBytes
		if p.smallUsed < 0 {
			p.smallUsed = 0
		}
	}
	p.usedBytes -= e.SizeBytes
	if p.usedBytes < 0 {
		p.usedBytes = 0
	}
	delete(p.entries, key)
	if !p.ghostSet[key] {
		p.ghostSet[key] = true
		p.ghost = append(p.ghost, key)
		for len(p.ghost) > p.GhostCapCount {
			old := p.ghost[0]
			p.ghost = p.ghost[1:]
			delete(p.ghostSet, old)
		}
	}
}

func (p *S3FIFOTreePolicy) selectLowestMarginalVictim(l0PinnedSet map[string]bool) string {
	// Clock-decay pass on Main head if freq > 0 and no child depends on it.
	cleanedMain := make([]string, 0, len(p.main))
	for _, k := range p.main {
		if _, ok := p.entries[k]; ok {
			cleanedMain = append(cleanedMain, k)
		}
	}
	p.main = cleanedMain

	bestVictim := ""
	bestLossPerByte := 1e30

	for _, e := range p.entries {
		if e.Pinned {
			continue
		}
		// Enforce subtree lock: never orphan an active resident child unless child is evicted first,
		// so leaf nodes are naturally considered before ancestors unless the whole branch loses.
		if p.hasResidentChild(e.Key) {
			continue
		}
		effJ := e.DirectSavingJoules
		if e.Tier == TierL1DRAM && l0PinnedSet != nil && l0PinnedSet[e.Key] {
			// Duplicate L1 copy yields 0 immediate marginal hit saving while L0 copy is pinned.
			effJ = 0.0
		}
		freqMult := 1.0 + 0.5*float64(e.Freq)
		if e.Queue == QueueSmall {
			freqMult *= 0.5
		}
		lossPerByte := (effJ * freqMult) / float64(e.SizeBytes)
		if lossPerByte < bestLossPerByte || (lossPerByte == bestLossPerByte && (bestVictim == "" || e.InsertOrder < p.entries[bestVictim].InsertOrder)) {
			bestLossPerByte = lossPerByte
			bestVictim = e.Key
		}
	}
	return bestVictim
}

// TreeNode describes a prefix-tree block/node for exact ancestor-closed knapsack optimization.
type TreeNode struct {
	ID                 string    `json:"id"`
	ParentID           string    `json:"parent_id,omitempty"`
	Tier               Tier      `json:"tier"`
	CostUnits          int       `json:"cost_units"`
	DirectSavingJoules float64   `json:"direct_saving_joules"`
	Queue              QueueKind `json:"queue"`
	Freq               uint8     `json:"freq"`
}

// TreePlacementResult summarizes an optimal ancestor-closed subset selection.
type TreePlacementResult struct {
	RetainedIDs      []string `json:"retained_ids"`
	EvictedIDs       []string `json:"evicted_ids"`
	TotalSavedJoules float64  `json:"total_saved_joules"`
	UsedCostUnits    int      `json:"used_cost_units"`
	CapacityUnits    int      `json:"capacity_units"`
}

// SolveAncestorClosedTreeKnapsack selects a subset of nodes within capacityUnits maximizing single-best-path
// saved Joules subject to strict causal ancestor closure (a node yields zero gain if any ancestor is absent)
// and zero duplicate-copy double counting (an L1 node yields 0 immediate hit gain while its L0 peer is pinned).
func SolveAncestorClosedTreeKnapsack(nodes []TreeNode, capacityUnits int, l0Pinned map[string]bool) TreePlacementResult {
	if capacityUnits <= 0 || len(nodes) == 0 {
		ev := make([]string, 0, len(nodes))
		for _, n := range nodes {
			ev = append(ev, n.ID)
		}
		sort.Strings(ev)
		return TreePlacementResult{RetainedIDs: []string{}, EvictedIDs: ev, CapacityUnits: capacityUnits}
	}

	byID := make(map[string]TreeNode, len(nodes))
	ids := make([]string, 0, len(nodes))
	for _, nd := range nodes {
		if nd.CostUnits <= 0 {
			nd.CostUnits = 1
		}
		byID[nd.ID] = nd
		ids = append(ids, nd.ID)
	}
	sort.Strings(ids)

	ancestorsPresent := func(id string, chosen map[string]bool) bool {
		cur := id
		seen := make(map[string]bool, 8)
		for cur != "" {
			if seen[cur] || !chosen[cur] {
				return false
			}
			seen[cur] = true
			nd, ok := byID[cur]
			if !ok {
				return false
			}
			cur = nd.ParentID
		}
		return true
	}

	scoreSubset := func(chosen map[string]bool) (joules float64, cost int, s3Tie float64, ok bool) {
		for id := range chosen {
			cost += byID[id].CostUnits
		}
		if cost > capacityUnits {
			return -1, cost, -1, false
		}
		for id := range chosen {
			nd := byID[id]
			qBonus := 1.0
			if nd.Queue == QueueSmall {
				qBonus = 0.25
			}
			s3Tie += qBonus + 0.1*float64(nd.Freq)
			if !ancestorsPresent(id, chosen) {
				continue
			}
			if nd.Tier == TierL1DRAM && l0Pinned != nil && l0Pinned[id] {
				continue
			}
			joules += nd.DirectSavingJoules
		}
		return joules, cost, s3Tie, true
	}

	bestChosen := make(map[string]bool)
	bestJ := 0.0
	bestCost := 0
	bestTie := -1.0

	if len(ids) <= 18 {
		limit := 1 << len(ids)
		for mask := 0; mask < limit; mask++ {
			cand := make(map[string]bool)
			for i, id := range ids {
				if (mask>>i)&1 == 1 {
					cand[id] = true
				}
			}
			j, c, tie, ok := scoreSubset(cand)
			if !ok {
				continue
			}
			if j > bestJ+1e-9 || (absFloat(j-bestJ) <= 1e-9 && (c < bestCost || (c == bestCost && tie > bestTie))) {
				bestJ = j
				bestCost = c
				bestTie = tie
				bestChosen = cand
			}
		}
	} else {
		// Ancestor-chain bundle greedy selection for large candidate sets.
		rem := capacityUnits
		for rem > 0 {
			bestRatio := 0.0
			var bestBundle []string
			curBaseJ, _, _, _ := scoreSubset(bestChosen)
			for _, id := range ids {
				if bestChosen[id] {
					continue
				}
				var chain []string
				cur := id
				valid := true
				seen := make(map[string]bool)
				for cur != "" {
					if seen[cur] {
						valid = false
						break
					}
					seen[cur] = true
					nd, exists := byID[cur]
					if !exists {
						valid = false
						break
					}
					if !bestChosen[cur] {
						chain = append(chain, cur)
					}
					cur = nd.ParentID
				}
				if !valid || len(chain) == 0 {
					continue
				}
				bundleCost := 0
				trial := make(map[string]bool, len(bestChosen)+len(chain))
				for k := range bestChosen {
					trial[k] = true
				}
				for _, cID := range chain {
					bundleCost += byID[cID].CostUnits
					trial[cID] = true
				}
				if bundleCost <= 0 || bundleCost > rem {
					continue
				}
				afterJ, _, _, ok := scoreSubset(trial)
				if !ok {
					continue
				}
				ratio := (afterJ - curBaseJ) / float64(bundleCost)
				if ratio > bestRatio {
					bestRatio = ratio
					bestBundle = chain
				}
			}
			if len(bestBundle) == 0 {
				break
			}
			for _, cID := range bestBundle {
				bestChosen[cID] = true
				rem -= byID[cID].CostUnits
			}
		}
		bestJ, bestCost, _, _ = scoreSubset(bestChosen)
	}

	ret := make([]string, 0, len(bestChosen))
	ev := make([]string, 0, len(ids)-len(bestChosen))
	for _, id := range ids {
		if bestChosen[id] {
			ret = append(ret, id)
		} else {
			ev = append(ev, id)
		}
	}
	return TreePlacementResult{
		RetainedIDs:      ret,
		EvictedIDs:       ev,
		TotalSavedJoules: round4(bestJ),
		UsedCostUnits:    bestCost,
		CapacityUnits:    capacityUnits,
	}
}

func absFloat(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}
