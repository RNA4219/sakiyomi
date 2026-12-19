package kvtier

import (
	"math"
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
	Key                string    `json:"key"`
	ParentKey          string    `json:"parent_key,omitempty"`
	Tier               Tier      `json:"tier"`
	SizeBytes          int64     `json:"size_bytes"`
	CostUnits          int       `json:"cost_units"`
	DirectSavingJoules float64   `json:"direct_saving_joules"`
	Queue              QueueKind `json:"queue"`
	Freq               uint8     `json:"freq"` // 2-bit saturating counter [0..3]
	Pinned             bool      `json:"pinned"`
	InsertOrder        uint64    `json:"insert_order"`
}

// S3FIFOTreePolicy combines scan-resistant S3-FIFO candidate nomination with ancestor-closed,
// non-double-counted marginal-Joules prefix-tree eviction across L0/L1/L2.
type S3FIFOTreePolicy struct {
	CapacityBytes int64
	SmallCapBytes int64
	GhostCapCount int

	seq        uint64
	usedBytes  int64
	smallUsed  int64
	small      []string
	main       []string
	ghost      []string
	ghostSet   map[string]bool
	entries    map[string]*S3Entry
	childCount map[string]int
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
		childCount:    make(map[string]int),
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
		// Reconcile accounting if SizeBytes or ParentKey changed on re-admit.
		delta := entry.SizeBytes - existing.SizeBytes
		p.usedBytes += delta
		if existing.Queue == QueueSmall {
			p.smallUsed += delta
		}
		if existing.ParentKey != entry.ParentKey {
			if existing.ParentKey != "" && p.childCount[existing.ParentKey] > 0 {
				p.childCount[existing.ParentKey]--
			}
			if entry.ParentKey != "" {
				p.childCount[entry.ParentKey]++
			}
			existing.ParentKey = entry.ParentKey
		}
		existing.SizeBytes = entry.SizeBytes
		existing.CostUnits = entry.CostUnits
		existing.DirectSavingJoules = entry.DirectSavingJoules
		existing.Pinned = entry.Pinned
	} else {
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
		if e.ParentKey != "" {
			p.childCount[e.ParentKey]++
		}
		p.usedBytes += e.SizeBytes
	}

	// 1. Drain Small queue ONLY when Small itself exceeds SmallCapBytes (with >1 item in Small).
	// When Main is full and Small is within its 10% budget, eviction MUST come from Main—never
	// self-evicting a newly admitted first-seen block!
	for p.smallUsed > p.SmallCapBytes && len(p.small) > 1 {
		headKey := p.small[0]
		p.small = p.small[1:]
		he, ok := p.entries[headKey]
		if !ok || he.Queue != QueueSmall {
			continue
		}
		if he.Freq > 0 || he.Pinned || p.childCount[headKey] > 0 {
			p.smallUsed -= he.SizeBytes
			if p.smallUsed < 0 {
				p.smallUsed = 0
			}
			he.Queue = QueueMain
			if he.Freq > 0 {
				he.Freq--
			}
			p.main = append(p.main, headKey)
		} else {
			// Note: removeEntryToGhost subtracts smallUsed once when he.Queue == QueueSmall.
			p.removeEntryToGhost(headKey)
			evicted = append(evicted, headKey)
		}
	}

	// 2. While total usedBytes exceeds CapacityBytes, run S3-FIFO Clock decay on Main and evict the lowest
	// marginal-Joules leaf candidate (preferring Main victims when Small <= SmallCapBytes).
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
		// Compact removed key out of p.small if still present.
		if len(p.small) > 0 {
			dst := p.small[:0]
			for _, k := range p.small {
				if k != key {
					dst = append(dst, k)
				}
			}
			p.small = dst
		}
	}
	if e.ParentKey != "" && p.childCount[e.ParentKey] > 0 {
		p.childCount[e.ParentKey]--
		if p.childCount[e.ParentKey] == 0 {
			delete(p.childCount, e.ParentKey)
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
	// Compact dead keys and execute real S3-FIFO Clock decay on Main head:
	// entries with Freq > 0 get decremented and rotated to tail so stale Freq==3 blocks decay naturally!
	cleanedMain := make([]string, 0, len(p.main))
	for _, k := range p.main {
		if e, ok := p.entries[k]; ok && e.Queue == QueueMain {
			cleanedMain = append(cleanedMain, k)
		}
	}
	p.main = cleanedMain

	maxRotations := len(p.main)
	for rot := 0; rot < maxRotations && len(p.main) > 0; rot++ {
		hk := p.main[0]
		he := p.entries[hk]
		if he != nil && !he.Pinned && p.childCount[hk] == 0 && he.Freq > 0 {
			he.Freq--
			p.main = append(p.main[1:], hk)
			continue
		}
		break
	}

	preferMain := p.smallUsed <= p.SmallCapBytes

	pickFrom := func(onlyMain bool) string {
		bestVictim := ""
		bestLossPerByte := math.MaxFloat64
		for _, e := range p.entries {
			if e.Pinned || p.childCount[e.Key] > 0 {
				continue
			}
			if onlyMain && e.Queue != QueueMain {
				continue
			}
			effJ := e.DirectSavingJoules
			if e.Tier == TierL1DRAM && l0PinnedSet != nil && l0PinnedSet[e.Key] {
				effJ = 0.0
			}
			freqMult := 1.0 + 0.5*float64(e.Freq)
			if e.Queue == QueueSmall {
				freqMult *= 0.5
			}
			lossPerByte := (effJ * freqMult) / float64(e.SizeBytes)
			if lossPerByte < bestLossPerByte ||
				(lossPerByte == bestLossPerByte && (bestVictim == "" || e.InsertOrder < p.entries[bestVictim].InsertOrder)) {
				bestLossPerByte = lossPerByte
				bestVictim = e.Key
			}
		}
		return bestVictim
	}

	if preferMain {
		if v := pickFrom(true); v != "" {
			return v
		}
	}
	return pickFrom(false)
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

type dpCell struct {
	ok     bool
	joules float64
	tie    float64
	take   []string
}

func betterDPCell(a, b dpCell) bool {
	if !b.ok {
		return a.ok
	}
	if !a.ok {
		return false
	}
	if math.Abs(a.joules-b.joules) > 1e-9 {
		return a.joules > b.joules
	}
	return a.tie > b.tie+1e-9
}

// SolveAncestorClosedTreeKnapsack solves the exact ancestor-closed Tree Knapsack problem via post-order
// dynamic programming (`O(N * C^2)`) across arbitrary tree sizes (`N <= 18` AND `N > 18`!), guaranteeing:
//   1. Strict causal ancestor closure: a child node can NEVER be retained unless its entire ancestor chain is retained.
//   2. Y-branch shared-root optimality: shared zero-direct-Joule roots (`P -> {A, B}`) are never starved by greedy ratios.
//   3. Zero duplicate-copy double counting: an L1 node whose L0 peer is pinned contributes 0 immediate marginal Joules.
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

	// Detect cycles; only cycle-free rooted trees enter the forest rooted at virtual super-root "".
	children := make(map[string][]string)
	var roots []string
	for _, id := range ids {
		nd := byID[id]
		if !isAcyclicToRoot(id, byID) {
			continue
		}
		if nd.ParentID == "" {
			roots = append(roots, id)
		} else {
			children[nd.ParentID] = append(children[nd.ParentID], id)
		}
	}

	nodeGain := func(nd TreeNode) (j float64, tie float64) {
		qBonus := 1.0
		if nd.Queue == QueueSmall {
			qBonus = 0.25
		}
		tie = qBonus + 0.1*float64(nd.Freq)
		if nd.Tier == TierL1DRAM && l0Pinned != nil && l0Pinned[nd.ID] {
			return 0.0, tie
		}
		return nd.DirectSavingJoules, tie
	}

	var solveSubtree func(u string) []dpCell
	solveSubtree = func(u string) []dpCell {
		nd := byID[u]
		dp := make([]dpCell, capacityUnits+1)
		// Option 0: omit u (and therefore its entire subtree by ancestor closure) -> cost 0, gain 0.
		dp[0] = dpCell{ok: true, joules: 0, tie: 0}

		if nd.CostUnits > capacityUnits {
			return dp
		}
		jSelf, tieSelf := nodeGain(nd)
		sub := make([]dpCell, capacityUnits+1)
		sub[nd.CostUnits] = dpCell{
			ok:     true,
			joules: jSelf,
			tie:    tieSelf,
			take:   []string{u},
		}

		for _, ch := range children[u] {
			chDP := solveSubtree(ch)
			next := make([]dpCell, capacityUnits+1)
			for c1 := nd.CostUnits; c1 <= capacityUnits; c1++ {
				if !sub[c1].ok {
					continue
				}
				for c2 := 0; c1+c2 <= capacityUnits; c2++ {
					if !chDP[c2].ok {
						continue
					}
					mergedTake := make([]string, 0, len(sub[c1].take)+len(chDP[c2].take))
					mergedTake = append(mergedTake, sub[c1].take...)
					mergedTake = append(mergedTake, chDP[c2].take...)
					cand := dpCell{
						ok:     true,
						joules: sub[c1].joules + chDP[c2].joules,
						tie:    sub[c1].tie + chDP[c2].tie,
						take:   mergedTake,
					}
					if betterDPCell(cand, next[c1+c2]) {
						next[c1+c2] = cand
					}
				}
			}
			sub = next
		}

		for c := 1; c <= capacityUnits; c++ {
			if betterDPCell(sub[c], dp[c]) {
				dp[c] = sub[c]
			}
		}
		return dp
	}

	forestDP := make([]dpCell, capacityUnits+1)
	forestDP[0] = dpCell{ok: true}
	for _, r := range roots {
		rDP := solveSubtree(r)
		next := make([]dpCell, capacityUnits+1)
		for c1 := 0; c1 <= capacityUnits; c1++ {
			if !forestDP[c1].ok {
				continue
			}
			for c2 := 0; c1+c2 <= capacityUnits; c2++ {
				if !rDP[c2].ok {
					continue
				}
				merged := make([]string, 0, len(forestDP[c1].take)+len(rDP[c2].take))
				merged = append(merged, forestDP[c1].take...)
				merged = append(merged, rDP[c2].take...)
				cand := dpCell{
					ok:     true,
					joules: forestDP[c1].joules + rDP[c2].joules,
					tie:    forestDP[c1].tie + rDP[c2].tie,
					take:   merged,
				}
				if betterDPCell(cand, next[c1+c2]) {
					next[c1+c2] = cand
				}
			}
		}
		forestDP = next
	}

	bestC := 0
	for c := 1; c <= capacityUnits; c++ {
		if !forestDP[c].ok {
			continue
		}
		if forestDP[c].joules > forestDP[bestC].joules+1e-9 ||
			(math.Abs(forestDP[c].joules-forestDP[bestC].joules) <= 1e-9 &&
				c == bestC && forestDP[c].tie > forestDP[bestC].tie) {
			bestC = c
		}
	}

	chosenSet := make(map[string]bool, len(forestDP[bestC].take))
	for _, id := range forestDP[bestC].take {
		chosenSet[id] = true
	}
	ret := make([]string, 0, len(chosenSet))
	ev := make([]string, 0, len(ids)-len(chosenSet))
	for _, id := range ids {
		if chosenSet[id] {
			ret = append(ret, id)
		} else {
			ev = append(ev, id)
		}
	}
	return TreePlacementResult{
		RetainedIDs:      ret,
		EvictedIDs:       ev,
		TotalSavedJoules: round4(forestDP[bestC].joules),
		UsedCostUnits:    bestC,
		CapacityUnits:    capacityUnits,
	}
}

func isAcyclicToRoot(id string, byID map[string]TreeNode) bool {
	seen := make(map[string]bool, 8)
	cur := id
	for cur != "" {
		if seen[cur] {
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
