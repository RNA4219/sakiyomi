package planner

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/RNA4219/sakiyomi/connector"
	"github.com/RNA4219/sakiyomi/kvtier"
	"github.com/RNA4219/sakiyomi/store"
)

// RenderFormat specifies how evidence blocks are serialized into LLM context.
type RenderFormat string

const (
	FormatAuto         RenderFormat = "auto"
	FormatFactDSL      RenderFormat = "fact_dsl"
	FormatHeaderTSV    RenderFormat = "tsv"
	FormatCompactProse RenderFormat = "prose"
)

// Standard11Budgets defines the canonical 11 context evidence budgets (-1 represents Full Context).
var Standard11Budgets = []int{0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, -1}

// CanonicalSystemPreamble provides a deterministic, query-agnostic head anchor maximizing Turn-1..N prefix reuse
// while instructing concise, exact grounded answers without verbose filler token bloat.
const CanonicalSystemPreamble = "You are a precise grounded reasoning assistant. Answer concisely (<= 25 words) strictly from the provided versioned evidence records, preserving exact numbers, units, negations, temporal intervals, and active exceptions. If the evidence is insufficient, output ONLY ABSTAIN."

// EquivalenceGroup groups indivisible rule->exception and chronological chains whose internal relative order
// must NEVER be inverted during KV prefix-trie reordering.
type EquivalenceGroup struct {
	GroupKey          string             `json:"group_key"`
	PrimaryEntityKey  string             `json:"primary_entity_key,omitempty"`
	Records           []store.FactRecord `json:"records"`
	Volatility        float64            `json:"volatility"`
	MaxScore          float64            `json:"max_score"`
	IsImmutableZoneA  bool               `json:"is_immutable_zone_a"`
	IsClosureRequired bool               `json:"is_closure_required,omitempty"`
}

// BuildEquivalenceGroups partitions closed facts into indivisible semantic groups and orders each group internally
// via deterministic Kahn topological sort over `DependsOn` and `ExceptionOf` edges (tie-breaking chronologically by
// `(ValidFrom, KnownSeq, RevisionDigest)`), eliminating non-transitive comparator 3-cycles!
func BuildEquivalenceGroups(records []store.FactRecord, scoreByDigest map[string]float64) []EquivalenceGroup {
	if len(records) == 0 {
		return nil
	}

	parent := make([]int, len(records))
	for i := range parent {
		parent[i] = i
	}
	find := func(x int) int {
		for parent[x] != x {
			parent[x] = parent[parent[x]]
			x = parent[x]
		}
		return x
	}
	union := func(a, b int) {
		ra, rb := find(a), find(b)
		if ra != rb {
			parent[rb] = ra
		}
	}

	entAttrOwner := make(map[string]int)
	factIDIndices := make(map[string][]int)
	for i, r := range records {
		factIDIndices[r.FactID] = append(factIDIndices[r.FactID], i)
		eaKey := strings.ToLower(r.Entity) + "\x00" + strings.ToLower(r.Attribute)
		if prev, ok := entAttrOwner[eaKey]; ok {
			union(prev, i)
		} else {
			entAttrOwner[eaKey] = i
		}
	}
	for i, r := range records {
		if r.ExceptionOf != "" {
			for _, j := range factIDIndices[r.ExceptionOf] {
				union(j, i)
			}
		}
		for _, dep := range r.DependsOn {
			for _, j := range factIDIndices[dep] {
				union(j, i)
			}
		}
	}

	buckets := make(map[int][]store.FactRecord)
	for i, r := range records {
		root := find(i)
		buckets[root] = append(buckets[root], r)
	}

	rootKeys := make([]int, 0, len(buckets))
	for k := range buckets {
		rootKeys = append(rootKeys, k)
	}
	sort.Ints(rootKeys)

	referencedBase := make(map[string]bool)
	for _, r := range records {
		if r.ExceptionOf != "" {
			referencedBase[r.ExceptionOf] = true
		}
		for _, dep := range r.DependsOn {
			referencedBase[dep] = true
		}
	}

	groups := make([]EquivalenceGroup, 0, len(buckets))
	for _, rk := range rootKeys {
		members := topologicalOrderGroupMembers(buckets[rk])
		maxVol := 0.0
		maxSc := 0.0
		closureReq := len(members) > 1
		var digests []string
		for _, m := range members {
			if m.Volatility > maxVol {
				maxVol = m.Volatility
			}
			if m.ExceptionOf != "" || len(m.DependsOn) > 0 || referencedBase[m.FactID] {
				closureReq = true
			}
			if scoreByDigest != nil {
				if sc := scoreByDigest[m.RevisionDigest]; sc > maxSc {
					maxSc = sc
				}
			}
			digests = append(digests, m.RevisionDigest)
		}
		entKey := ""
		if len(members) > 0 {
			entKey = strings.ToLower(strings.TrimSpace(members[0].Entity))
		}
		groups = append(groups, EquivalenceGroup{
			GroupKey:          strings.Join(digests, "+"),
			PrimaryEntityKey:  entKey,
			Records:           members,
			Volatility:        maxVol,
			MaxScore:          maxSc,
			IsImmutableZoneA:  maxVol <= 0.35,
			IsClosureRequired: closureReq,
		})
	}
	return groups
}

// topologicalOrderGroupMembers performs Kahn topological ordering where `u -> v` whenever `v` is an exception of `u`,
// `v` depends on `u`, or `u` and `v` share `(Entity, Attribute)` with `u.ValidFrom < v.ValidFrom`.
func topologicalOrderGroupMembers(members []store.FactRecord) []store.FactRecord {
	n := len(members)
	if n <= 1 {
		return append([]store.FactRecord(nil), members...)
	}

	lessRecord := func(a, b store.FactRecord) bool {
		if a.ValidFrom != b.ValidFrom {
			return a.ValidFrom < b.ValidFrom
		}
		if a.KnownSeq != b.KnownSeq {
			return a.KnownSeq < b.KnownSeq
		}
		if a.FactID != b.FactID {
			return a.FactID < b.FactID
		}
		return a.RevisionDigest < b.RevisionDigest
	}

	// Pre-sort canonically so tie-breaks are 100% transitive and deterministic.
	sorted := append([]store.FactRecord(nil), members...)
	sort.Slice(sorted, func(i, j int) bool {
		return lessRecord(sorted[i], sorted[j])
	})

	adj := make([][]int, n)
	inDeg := make([]int, n)
	hasEdge := make(map[[2]int]bool)
	addEdge := func(u, v int) {
		if u == v || hasEdge[[2]int{u, v}] {
			return
		}
		hasEdge[[2]int{u, v}] = true
		adj[u] = append(adj[u], v)
		inDeg[v]++
	}

	byFactID := make(map[string][]int)
	for i, r := range sorted {
		byFactID[r.FactID] = append(byFactID[r.FactID], i)
	}
	for i, r := range sorted {
		if r.ExceptionOf != "" {
			for _, u := range byFactID[r.ExceptionOf] {
				addEdge(u, i)
			}
		}
		for _, dep := range r.DependsOn {
			for _, u := range byFactID[dep] {
				addEdge(u, i)
			}
		}
		for j := 0; j < n; j++ {
			if i != j &&
				strings.EqualFold(sorted[j].Entity, r.Entity) &&
				strings.EqualFold(sorted[j].Attribute, r.Attribute) &&
				sorted[j].ValidFrom < r.ValidFrom {
				addEdge(j, i)
			}
		}
	}

	placed := make([]bool, n)
	out := make([]store.FactRecord, 0, n)
	for len(out) < n {
		pick := -1
		for i := 0; i < n; i++ {
			if !placed[i] && inDeg[i] == 0 {
				pick = i
				break // sorted[] is already in strict canonical tie-break order!
			}
		}
		if pick == -1 {
			// Cycle fallback: break at earliest remaining canonical record.
			for i := 0; i < n; i++ {
				if !placed[i] {
					pick = i
					break
				}
			}
		}
		placed[pick] = true
		out = append(out, sorted[pick])
		for _, nxt := range adj[pick] {
			if inDeg[nxt] > 0 {
				inDeg[nxt]--
			}
		}
	}
	return out
}

func shortDigest(r store.FactRecord) string {
	d := r.RevisionDigest
	if d == "" {
		cp := r
		d = cp.ComputeRevisionDigest()
	}
	if len(d) > 12 {
		return d[:12]
	}
	return d
}

func sanitizeField(s string, escapePipe bool) string {
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "\t", " ")
	if escapePipe {
		s = strings.ReplaceAll(s, "|", "/")
	}
	return strings.TrimSpace(s)
}

// RenderGroupRecord serializes a single FactRecord without rank-dependent headers (preserving KV block identity)
// and escapes delimiter characters (`|`, `\t`, `\n`) to prevent prompt/field injection.
func RenderGroupRecord(r store.FactRecord, format RenderFormat) string {
	rev12 := shortDigest(r)
	pol := "+"
	if r.Polarity < 0 {
		pol = "NOT"
	}
	vSpan := fmt.Sprintf("%d..%d", r.ValidFrom, r.ValidTo)
	if r.ValidTo == 0 {
		vSpan = fmt.Sprintf("%d..open", r.ValidFrom)
	}
	valUnit := strings.TrimSpace(r.Value + " " + r.Unit)
	exTag := ""
	if r.ExceptionOf != "" {
		exTag = " exc_of=" + sanitizeField(r.ExceptionOf, true)
	}

	switch format {
	case FormatHeaderTSV:
		return fmt.Sprintf("%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s",
			sanitizeField(r.FactID, false),
			sanitizeField(r.Entity, false),
			sanitizeField(r.Attribute, false),
			pol,
			sanitizeField(valUnit, false),
			vSpan,
			sanitizeField(r.ExceptionOf, false),
			rev12,
			sanitizeField(r.Body, false))
	case FormatCompactProse:
		neg := ""
		if r.Polarity < 0 {
			neg = "[PROHIBITED/NEGATED] "
		}
		body := ""
		if r.Body != "" {
			body = " (" + sanitizeField(r.Body, false) + ")"
		}
		return fmt.Sprintf("- [%s@%s valid=%s%s] %s %s: %s%s%s",
			sanitizeField(r.FactID, false), rev12, vSpan, exTag,
			sanitizeField(r.Entity, false), sanitizeField(r.Attribute, false),
			neg, sanitizeField(valUnit, false), body)
	case FormatFactDSL:
		fallthrough
	default:
		extra := ""
		if r.Body != "" {
			extra = "|" + sanitizeField(r.Body, true)
		}
		return fmt.Sprintf("@F %s|%s|%s|%s|%s|%s%s|rev:%s%s",
			sanitizeField(r.FactID, true),
			sanitizeField(r.Entity, true),
			sanitizeField(r.Attribute, true),
			pol,
			sanitizeField(valUnit, true),
			vSpan,
			exTag,
			rev12,
			extra)
	}
}

// RenderGroupBlock renders all records of one EquivalenceGroup as a newline-terminated string.
func RenderGroupBlock(g EquivalenceGroup, format RenderFormat) string {
	var sb strings.Builder
	for _, r := range g.Records {
		sb.WriteString(RenderGroupRecord(r, format))
		sb.WriteByte('\n')
	}
	return sb.String()
}

// RenderZoneAPrefixOnly renders ONLY the query-agnostic Zone A prefix (`[ZONE_A:CANONICAL_PREFIX]\n...`)
// without trailing `[QUERY]`, avoiding query-dependent BPE boundary bleed during Zone A prefix ordering & pre-warming!
func RenderZoneAPrefixOnly(zoneA []EquivalenceGroup, format RenderFormat) string {
	if len(zoneA) == 0 {
		return ""
	}
	var sb strings.Builder
	if format == FormatHeaderTSV {
		sb.WriteString("id\tentity\tattr\tpol\tvalue\tvalid\texc_of\trev\tnote\n")
	}
	sb.WriteString("[ZONE_A:CANONICAL_PREFIX]\n")
	for _, g := range zoneA {
		sb.WriteString(RenderGroupBlock(g, format))
	}
	return sb.String()
}

// RenderUserBody renders the user-message body (`evidenceOnly + [QUERY]\n<query>`), which is then wrapped
// in `ChatEnvelope` (`Head + userBody + Tail`) for unified exact tokenization and `/completion` execution.
func RenderUserBody(zoneA, zoneB []EquivalenceGroup, query string, format RenderFormat) (evidenceOnly string, userBody string) {
	var sbEv strings.Builder
	if format == FormatHeaderTSV && (len(zoneA)+len(zoneB)) > 0 {
		sbEv.WriteString("id\tentity\tattr\tpol\tvalue\tvalid\texc_of\trev\tnote\n")
	}
	if len(zoneA) > 0 {
		sbEv.WriteString("[ZONE_A:CANONICAL_PREFIX]\n")
		for _, g := range zoneA {
			sbEv.WriteString(RenderGroupBlock(g, format))
		}
	}
	if len(zoneB) > 0 {
		sbEv.WriteString("[ZONE_B:ADAPTIVE_DELTA]\n")
		for _, g := range zoneB {
			sbEv.WriteString(RenderGroupBlock(g, format))
		}
	}
	evidenceOnly = sbEv.String()

	var sbBody strings.Builder
	if evidenceOnly != "" {
		sbBody.WriteString(evidenceOnly)
		sbBody.WriteByte('\n')
	}
	sbBody.WriteString("[QUERY]\n")
	sbBody.WriteString(strings.TrimSpace(query))
	userBody = sbBody.String()
	return evidenceOnly, userBody
}

// RenderTwoZonePrompt preserves backwards-compatible standalone rendering (`CanonicalSystemPreamble + userBody`).
func RenderTwoZonePrompt(zoneA, zoneB []EquivalenceGroup, query string, format RenderFormat) (evidenceOnly string, fullPrompt string) {
	ev, body := RenderUserBody(zoneA, zoneB, query, format)
	return ev, CanonicalSystemPreamble + "\n\n" + body
}

// PreparedFormatCache pre-tokenizes EquivalenceGroups concurrently (`O(G)` total `/tokenize` calls with in-memory token reuse),
// eliminating sequential HTTP `/tokenize` waterfalls and cross-turn format-switching KV invalidation.
type PreparedFormatCache struct {
	mu                   sync.Mutex
	Envelope             connector.ChatEnvelope
	BasePrompt           string
	BaseTokens           []int32
	RankedGroups         []EquivalenceGroup
	MaxSeedScore         float64
	CoreEntitySet        map[string]bool
	PositiveUtilityLimit int
	TokenizedUpTo        map[RenderFormat]int
	GroupTokLen          map[RenderFormat][]int
	GroupBodyByKey       map[RenderFormat]map[string][]int32
	HeaderOverhead       map[RenderFormat]int
	HeaderPrefixTokens   map[RenderFormat][]int32
}

func populateFormatTokensUpTo(
	ctx context.Context,
	rt connector.Runtime,
	cache *PreparedFormatCache,
	f RenderFormat,
	limit int,
) error {
	n := len(cache.RankedGroups)
	if limit < 0 || limit > n {
		limit = n
	}
	cache.mu.Lock()
	prevUpTo := cache.TokenizedUpTo[f]
	_, haveHeader := cache.HeaderOverhead[f]
	if haveHeader && prevUpTo >= limit {
		cache.mu.Unlock()
		return nil
	}
	cache.mu.Unlock()

	var hToks, hdrPrefToks []int32
	if !haveHeader {
		hStr := "[ZONE_A:CANONICAL_PREFIX]\n"
		if f == FormatHeaderTSV {
			hStr = "id\tentity\tattr\tpol\tvalue\tvalid\texc_of\trev\tnote\n[ZONE_A:CANONICAL_PREFIX]\n"
		}
		var hErr error
		hToks, hErr = rt.Tokenize(ctx, hStr, false)
		if hErr != nil {
			return hErr
		}
		var hpErr error
		hdrPrefToks, hpErr = rt.Tokenize(ctx, cache.Envelope.WrapPrefix(hStr), true)
		if hpErr != nil {
			return hpErr
		}
	}

	cache.mu.Lock()
	if _, ok := cache.HeaderOverhead[f]; !ok && len(hToks) > 0 {
		cache.HeaderOverhead[f] = len(hToks)
		cache.HeaderPrefixTokens[f] = hdrPrefToks
		cache.GroupTokLen[f] = make([]int, n)
		cache.GroupBodyByKey[f] = make(map[string][]int32, n)
	}
	startIdx := cache.TokenizedUpTo[f]
	if startIdx >= limit {
		cache.mu.Unlock()
		return nil
	}
	cache.mu.Unlock()

	count := limit - startIdx
	sliceLens := make([]int, count)
	sliceToks := make([][]int32, count)

	// Bounded 8-worker concurrent tokenization ONLY over the demand slice [startIdx : limit).
	const workers = 8
	jobs := make(chan int, count)
	for i := 0; i < count; i++ {
		jobs <- i
	}
	close(jobs)

	var wg sync.WaitGroup
	var firstErr error
	var errOnce sync.Once
	wCount := workers
	if count < wCount {
		wCount = count
	}
	for w := 0; w < wCount; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for relIdx := range jobs {
				absIdx := startIdx + relIdx
				blk := RenderGroupBlock(cache.RankedGroups[absIdx], f)
				t, tErr := rt.Tokenize(ctx, blk, false)
				if tErr != nil {
					errOnce.Do(func() { firstErr = tErr })
					return
				}
				sliceLens[relIdx] = len(t)
				sliceToks[relIdx] = t
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}

	cache.mu.Lock()
	arr := cache.GroupTokLen[f]
	byKey := cache.GroupBodyByKey[f]
	for i := 0; i < count; i++ {
		absIdx := startIdx + i
		if absIdx >= cache.TokenizedUpTo[f] {
			arr[absIdx] = sliceLens[i]
			byKey[cache.RankedGroups[absIdx].GroupKey] = sliceToks[i]
		}
	}
	if limit > cache.TokenizedUpTo[f] {
		cache.TokenizedUpTo[f] = limit
	}
	cache.mu.Unlock()
	return nil
}

// PrepareFormatTokenCache resolves the server's exact `ChatEnvelope` (`POST /apply-template`) and concurrently pre-tokenizes
// group blocks using sticky `FormatFactDSL` by default (lazily tokenizing secondary formats only on tight sub-256 budgets).
func PrepareFormatTokenCache(
	ctx context.Context,
	rt connector.Runtime,
	groups []EquivalenceGroup,
	query string,
	requestedFormat RenderFormat,
) (*PreparedFormatCache, error) {
	env, err := rt.ResolveChatEnvelope(ctx, CanonicalSystemPreamble)
	if err != nil {
		return nil, err
	}
	_, emptyBody := RenderUserBody(nil, nil, query, FormatFactDSL)
	basePrompt := env.WrapPrompt(emptyBody)
	baseToks, err := rt.Tokenize(ctx, basePrompt, true)
	if err != nil {
		return nil, err
	}

	qLower := strings.ToLower(query)
	entityInQuery := func(ek string) bool {
		return len(ek) >= 3 && strings.Contains(qLower, ek)
	}

	maxSc := 0.0
	nonCoreScores := make([]float64, 0, len(groups))
	for _, g := range groups {
		if g.MaxScore > maxSc {
			maxSc = g.MaxScore
		}
		if !entityInQuery(g.PrimaryEntityKey) && !g.IsClosureRequired {
			nonCoreScores = append(nonCoreScores, g.MaxScore)
		}
	}
	if maxSc <= 0 {
		maxSc = 1.0
	}
	sort.Slice(nonCoreScores, func(i, j int) bool { return nonCoreScores[i] > nonCoreScores[j] })
	hasClusterHaystack := len(nonCoreScores) >= 6 && nonCoreScores[5] > 0
	clusterRefSc := maxSc
	if hasClusterHaystack {
		clusterRefSc = nonCoreScores[5]
	}

	suppBand := func(g EquivalenceGroup) int {
		if hasClusterHaystack && g.MaxScore > 1.75*clusterRefSc {
			return 2 // High-salience secondary / 1-hop associative target
		}
		if g.IsClosureRequired || (hasClusterHaystack && g.MaxScore >= 0.48*clusterRefSc) {
			return 1 // Same-domain canonical cluster shard
		}
		if !hasClusterHaystack && g.MaxScore/maxSc >= 0.18 {
			return 1
		}
		return 0 // Weak cross-domain tail
	}

	ranked := append([]EquivalenceGroup(nil), groups...)
	sort.SliceStable(ranked, func(i, j int) bool {
		ei := entityInQuery(ranked[i].PrimaryEntityKey)
		ej := entityInQuery(ranked[j].PrimaryEntityKey)
		if ei != ej {
			return ei
		}
		if !ei && !ej {
			bi := suppBand(ranked[i])
			bj := suppBand(ranked[j])
			if bi != bj {
				return bi > bj
			}
			if bi <= 1 {
				if ranked[i].PrimaryEntityKey != ranked[j].PrimaryEntityKey {
					return ranked[i].PrimaryEntityKey < ranked[j].PrimaryEntityKey
				}
				if ranked[i].Volatility != ranked[j].Volatility {
					return ranked[i].Volatility < ranked[j].Volatility
				}
				return ranked[i].GroupKey < ranked[j].GroupKey
			}
		}
		if ranked[i].MaxScore != ranked[j].MaxScore {
			return ranked[i].MaxScore > ranked[j].MaxScore
		}
		if ranked[i].Volatility != ranked[j].Volatility {
			return ranked[i].Volatility < ranked[j].Volatility
		}
		return ranked[i].GroupKey < ranked[j].GroupKey
	})

	coreEntities := make(map[string]bool)
	for rIdx, g := range ranked {
		if entityInQuery(g.PrimaryEntityKey) || (rIdx < 3 && suppBand(g) == 2) {
			if g.PrimaryEntityKey != "" {
				coreEntities[g.PrimaryEntityKey] = true
			}
		}
	}
	if len(coreEntities) == 0 {
		for rIdx, g := range ranked {
			rel := g.MaxScore / maxSc
			if rIdx == 0 || (rIdx == 1 && rel >= 0.45) || (rIdx < 3 && g.IsClosureRequired) {
				if g.PrimaryEntityKey != "" {
					coreEntities[g.PrimaryEntityKey] = true
				}
			}
		}
	}

	posLimit := 0
	for rIdx, g := range ranked {
		rel := g.MaxScore / maxSc
		if coreEntities[g.PrimaryEntityKey] || rIdx == 0 || (rIdx < 5 && rel >= 0.32) || (rIdx < 4 && g.IsClosureRequired) {
			posLimit = rIdx + 1
		}
	}
	initTokLimit := posLimit + 4
	if initTokLimit < 8 {
		initTokLimit = 8
	}
	if initTokLimit > len(ranked) {
		initTokLimit = len(ranked)
	}

	cache := &PreparedFormatCache{
		Envelope:             env,
		BasePrompt:           basePrompt,
		BaseTokens:           baseToks,
		RankedGroups:         ranked,
		MaxSeedScore:         maxSc,
		CoreEntitySet:        coreEntities,
		PositiveUtilityLimit: initTokLimit,
		TokenizedUpTo:        make(map[RenderFormat]int, 3),
		GroupTokLen:          make(map[RenderFormat][]int, 3),
		GroupBodyByKey:       make(map[RenderFormat]map[string][]int32, 3),
		HeaderOverhead:       make(map[RenderFormat]int, 3),
		HeaderPrefixTokens:   make(map[RenderFormat][]int32, 3),
	}

	primaryFmt := requestedFormat
	if primaryFmt == "" || primaryFmt == FormatAuto {
		primaryFmt = FormatFactDSL
	}
	// Pre-tokenize only the positive-utility prefix slice upfront (CONTRA-040); tail background shards are tokenized lazily on demand.
	if err := populateFormatTokensUpTo(ctx, rt, cache, primaryFmt, initTokLimit); err != nil {
		return nil, err
	}
	return cache, nil
}

func canonicalLessGroup(a, b EquivalenceGroup) bool {
	if a.PrimaryEntityKey != b.PrimaryEntityKey {
		return a.PrimaryEntityKey < b.PrimaryEntityKey
	}
	if a.Volatility != b.Volatility {
		return a.Volatility < b.Volatility
	}
	return a.GroupKey < b.GroupKey
}

func orderZoneAInMemory(
	ctx context.Context,
	rt connector.Runtime,
	tierMgr *kvtier.Manager,
	salt kvtier.ExecutionSalt,
	env connector.ChatEnvelope,
	zoneA []EquivalenceGroup,
	format RenderFormat,
	cache *PreparedFormatCache,
) []EquivalenceGroup {
	if len(zoneA) <= 1 {
		return append([]EquivalenceGroup(nil), zoneA...)
	}
	var coreZA, suppZA []EquivalenceGroup
	for _, g := range zoneA {
		isCore := cache != nil && (cache.CoreEntitySet[g.PrimaryEntityKey] || g.IsClosureRequired)
		if isCore {
			coreZA = append(coreZA, g)
		} else {
			suppZA = append(suppZA, g)
		}
	}
	sort.SliceStable(coreZA, func(i, j int) bool { return canonicalLessGroup(coreZA[i], coreZA[j]) })
	sort.SliceStable(suppZA, func(i, j int) bool { return canonicalLessGroup(suppZA[i], suppZA[j]) })

	rem := make([]EquivalenceGroup, 0, len(zoneA))
	if len(suppZA) >= 2 && len(coreZA) > 0 {
		// Multi-shard window (CONTRA-041): place canonical query-agnostic domain-cluster shards FIRST (maximizing cross-query
		// prefix LCP across different entities in the same session/cluster) and place query-specific core target anchors AT THE
		// RECENCY TAIL of Zone A immediately adjacent to `[QUERY]` (eliminating 4k/8k Lost-in-the-Middle dilution!).
		rem = append(rem, suppZA...)
		rem = append(rem, coreZA...)
	} else {
		// Lean budget (`len(suppZA) <= 1`, e.g., B<=256 / Dinkelbach auto / single-distractor anchor): keep core entity at head!
		rem = append(rem, coreZA...)
		rem = append(rem, suppZA...)
	}
	if tierMgr == nil || !tierMgr.HasAnyResidentBlocks() {
		return rem
	}

	var hdrToks []int32
	var bodyMap map[string][]int32
	if cache != nil {
		cache.mu.Lock()
		hdrToks = cache.HeaderPrefixTokens[format]
		bodyMap = cache.GroupBodyByKey[format]
		cache.mu.Unlock()
	}
	if len(hdrToks) == 0 {
		headerPrefix := env.WrapPrefix("[ZONE_A:CANONICAL_PREFIX]\n")
		if format == FormatHeaderTSV {
			headerPrefix = env.WrapPrefix("id\tentity\tattr\tpol\tvalue\tvalid\texc_of\trev\tnote\n[ZONE_A:CANONICAL_PREFIX]\n")
		}
		var err error
		hdrToks, err = rt.Tokenize(ctx, headerPrefix, true)
		if err != nil {
			return rem
		}
	}
	hdrLen := len(hdrToks)

	groupBodyToks := make([][]int32, len(rem))
	for i, g := range rem {
		if bodyMap != nil {
			if cached, ok := bodyMap[g.GroupKey]; ok {
				groupBodyToks[i] = cached
				continue
			}
		}
		t, err := rt.Tokenize(ctx, RenderGroupBlock(g, format), false)
		if err != nil {
			return rem
		}
		groupBodyToks[i] = t
	}

	curPrefixToks := append([]int32(nil), hdrToks...)
	ordered := make([]EquivalenceGroup, 0, len(rem))
	used := make([]bool, len(rem))

	for step := 0; step < len(rem); step++ {
		bestIdx := -1
		bestWeighted := -1.0
		for i := range rem {
			if used[i] {
				continue
			}
			trialToks := make([]int32, 0, len(curPrefixToks)+len(groupBodyToks[i]))
			trialToks = append(trialToks, curPrefixToks...)
			trialToks = append(trialToks, groupBodyToks[i]...)
			m := tierMgr.MatchBestPrefix(salt, trialToks)

			l0Gain := float64(maxInt(0, m.L0ReusableTokens-hdrLen)) * 1.00
			l1Gain := float64(maxInt(0, m.L1ReusableTokens-hdrLen)) * 0.72
			l2Gain := float64(maxInt(0, m.L2ReusableTokens-hdrLen)) * 0.40
			w := l0Gain
			if l1Gain > w {
				w = l1Gain
			}
			if l2Gain > w {
				w = l2Gain
			}
			if bestIdx == -1 || w > bestWeighted+1e-9 {
				bestWeighted = w
				bestIdx = i
			}
		}
		if bestWeighted <= 0 {
			for i := range rem {
				if !used[i] {
					ordered = append(ordered, rem[i])
				}
			}
			break
		}
		used[bestIdx] = true
		ordered = append(ordered, rem[bestIdx])
		curPrefixToks = append(curPrefixToks, groupBodyToks[bestIdx]...)
	}
	return ordered
}

// OrderZoneAByLiveResidency orders admitted Zone A groups so groups matching live L0 VRAM (`1.0x`), L1 DRAM (`0.72x`),
// or L2 NVMe (`0.40x`) prefix trees come first without `[QUERY]` BPE bleed, tie-breaking canonically by `(Entity, Volatility, GroupKey)`.
func OrderZoneAByLiveResidency(
	ctx context.Context,
	rt connector.Runtime,
	tierMgr *kvtier.Manager,
	salt kvtier.ExecutionSalt,
	env connector.ChatEnvelope,
	zoneA []EquivalenceGroup,
	format RenderFormat,
) []EquivalenceGroup {
	return orderZoneAInMemory(ctx, rt, tierMgr, salt, env, zoneA, format, nil)
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// SelectOptimalFormatAndGroups fits indivisible EquivalenceGroups into evidenceBudgetTokens (-1 = Full, >=0 = capped)
// using PreparedFormatCache in O(G) arithmetic + 1 exact whole-prompt BPE verification per candidate format!
func SelectOptimalFormatAndGroups(
	ctx context.Context,
	rt connector.Runtime,
	tierMgr *kvtier.Manager,
	salt kvtier.ExecutionSalt,
	groups []EquivalenceGroup,
	query string,
	evidenceBudgetTokens int,
	requestedFormat RenderFormat,
	prep ...*PreparedFormatCache,
) (
	chosenFormat RenderFormat,
	admittedZoneA []EquivalenceGroup,
	admittedZoneB []EquivalenceGroup,
	fullPrompt string,
	fullTokens []int32,
	evidenceTokens int,
	withheldByBudget []string,
	err error,
) {
	if evidenceBudgetTokens < -1 {
		return "", nil, nil, "", nil, 0, nil, fmt.Errorf("planner: invalid negative evidence budget %d (only -1 denotes Full)", evidenceBudgetTokens)
	}
	var cache *PreparedFormatCache
	if len(prep) > 0 && prep[0] != nil {
		cache = prep[0]
	} else {
		cache, err = PrepareFormatTokenCache(ctx, rt, groups, query, requestedFormat)
		if err != nil {
			return "", nil, nil, "", nil, 0, nil, err
		}
	}

	baseCount := len(cache.BaseTokens)
	if evidenceBudgetTokens == 0 || len(cache.RankedGroups) == 0 {
		var dropped []string
		for _, g := range cache.RankedGroups {
			for _, r := range g.Records {
				dropped = append(dropped, r.FactID)
			}
		}
		return FormatFactDSL, nil, nil, cache.BasePrompt, cache.BaseTokens, 0, dropped, nil
	}

	isAutoFmt := requestedFormat == "" || requestedFormat == FormatAuto
	candidates := []RenderFormat{requestedFormat}
	if isAutoFmt {
		// Sticky canonical FormatFactDSL preserves cross-turn byte-0 KV prefix identity;
		// only fall back to CompactProse on ultra-tight sub-192-token budgets if FactDSL fits 0 facts.
		candidates = []RenderFormat{FormatFactDSL}
	}

	bestAdmittedCount := -1
	bestWeightedNetPrefill := 1e18
	bestTotalTok := int(^uint(0) >> 1)

	evalFormatList := func(fmtList []RenderFormat, maxGroupCap int) error {
		for _, fmtCand := range fmtList {
			needLimit := len(cache.RankedGroups)
			if maxGroupCap > 0 && maxGroupCap < needLimit {
				needLimit = maxGroupCap
			} else if evidenceBudgetTokens > 0 {
				estCap := evidenceBudgetTokens/18 + 6
				if estCap < cache.PositiveUtilityLimit {
					estCap = cache.PositiveUtilityLimit
				}
				if estCap < needLimit {
					needLimit = estCap
				}
			}
			if pErr := populateFormatTokensUpTo(ctx, rt, cache, fmtCand, needLimit); pErr != nil {
				return pErr
			}
			cache.mu.Lock()
			gToks := cache.GroupTokLen[fmtCand]
			upTo := cache.TokenizedUpTo[fmtCand]
			estUsed := cache.HeaderOverhead[fmtCand]
			hdrLen := len(cache.HeaderPrefixTokens[fmtCand])
			cache.mu.Unlock()
			hasZoneB := false

			var zA, zB []EquivalenceGroup
			var keptIdx []int
			var dropped []string

			for idx, g := range cache.RankedGroups {
				if idx >= upTo {
					for _, r := range g.Records {
						dropped = append(dropped, r.FactID)
					}
					continue
				}
				addEst := gToks[idx]
				// Keep all immutable (`Volatility <= 0.35`) records inside Zone A (core anchors at head, supplemental at tail)
				// and reserve `[ZONE_B:ADAPTIVE_DELTA]` strictly for volatile live patches (`Volatility > 0.35`).
				inZoneA := g.IsImmutableZoneA
				if !inZoneA && !hasZoneB {
					addEst += 8 // `[ZONE_B:ADAPTIVE_DELTA]\n` header allowance
				}
				if evidenceBudgetTokens > 0 && estUsed+addEst > evidenceBudgetTokens+4 {
					for _, r := range g.Records {
						dropped = append(dropped, r.FactID)
					}
					continue
				}
				estUsed += addEst
				if !inZoneA {
					hasZoneB = true
					zB = append(zB, g)
				} else {
					zA = append(zA, g)
				}
				keptIdx = append(keptIdx, idx)
			}

			// Order Zone A in-memory (`0` HTTP `/tokenize` RPCs!).
			zAOrdered := orderZoneAInMemory(ctx, rt, tierMgr, salt, cache.Envelope, zA, fmtCand, cache)

			// Exact whole-prompt chat-templated BPE verification (accounts for every cross-zone BPE merge!).
			var candFull string
			var candToks []int32
			for {
				_, userBody := RenderUserBody(zAOrdered, zB, query, fmtCand)
				candFull = cache.Envelope.WrapPrompt(userBody)
				candToks, err = rt.Tokenize(ctx, candFull, true)
				if err != nil {
					return err
				}
				evTok := maxInt(0, len(candToks)-baseCount)
				if evidenceBudgetTokens < 0 || evTok <= evidenceBudgetTokens || len(keptIdx) == 0 {
					break
				}
				lastIdx := keptIdx[len(keptIdx)-1]
				keptIdx = keptIdx[:len(keptIdx)-1]
				victimGroup := cache.RankedGroups[lastIdx]
				for _, r := range victimGroup.Records {
					dropped = append(dropped, r.FactID)
				}
				zA = zA[:0]
				zB = zB[:0]
				for _, ki := range keptIdx {
					gg := cache.RankedGroups[ki]
					if gg.IsImmutableZoneA {
						zA = append(zA, gg)
					} else {
						zB = append(zB, gg)
					}
				}
				zAOrdered = orderZoneAInMemory(ctx, rt, tierMgr, salt, cache.Envelope, zA, fmtCand, cache)
			}

			admittedFacts := 0
			for _, g := range zAOrdered {
				admittedFacts += len(g.Records)
			}
			for _, g := range zB {
				admittedFacts += len(g.Records)
			}

			weightedNetPrefill := float64(len(candToks))
			if tierMgr != nil {
				m := tierMgr.MatchBestPrefix(salt, candToks)
				effSaved := 0.0
				if m.L0ReusableTokens >= hdrLen+12 {
					effSaved = float64(m.L0ReusableTokens)
				}
				if s1 := float64(m.L1ReusableTokens) * 0.72; s1 > effSaved && m.L1ReusableTokens >= hdrLen+12 {
					effSaved = s1
				}
				if s2 := float64(m.L2ReusableTokens) * 0.40; s2 > effSaved && m.L2ReusableTokens >= hdrLen+12 {
					effSaved = s2
				}
				if float64(len(candToks))-effSaved < weightedNetPrefill {
					weightedNetPrefill = float64(len(candToks)) - effSaved
				}
			}

			if admittedFacts > bestAdmittedCount ||
				(admittedFacts == bestAdmittedCount &&
					(weightedNetPrefill < bestWeightedNetPrefill-1e-6 ||
						(weightedNetPrefill <= bestWeightedNetPrefill+1e-6 && len(candToks) < bestTotalTok))) {
				bestAdmittedCount = admittedFacts
				bestWeightedNetPrefill = weightedNetPrefill
				bestTotalTok = len(candToks)
				chosenFormat = fmtCand
				admittedZoneA = zAOrdered
				admittedZoneB = zB
				fullPrompt = candFull
				fullTokens = candToks
				evidenceTokens = maxInt(0, len(candToks)-baseCount)
				withheldByBudget = dropped
			}
		}
		return nil
	}

	if err := evalFormatList(candidates, 0); err != nil {
		return "", nil, nil, "", nil, 0, nil, err
	}
	// Sub-48-token budgets (`B=32 < K_min`) can never hold a provenance-grounded FactRecord, and TSV's 24-token header is
	// strictly dominated on `<= 192` tokens; only probe CompactProse on group 0 when FactDSL missed by `<= 8` tokens (CONTRA-040).
	if isAutoFmt && bestAdmittedCount == 0 && evidenceBudgetTokens >= 48 && evidenceBudgetTokens <= 192 {
		cache.mu.Lock()
		dslG := cache.GroupTokLen[FormatFactDSL]
		dslH := cache.HeaderOverhead[FormatFactDSL]
		firstEst := 999999
		if len(dslG) > 0 && dslG[0] > 0 {
			firstEst = dslH + dslG[0]
		}
		cache.mu.Unlock()
		if firstEst <= evidenceBudgetTokens+8 {
			if err := evalFormatList([]RenderFormat{FormatCompactProse}, 1); err != nil {
				return "", nil, nil, "", nil, 0, nil, err
			}
		}
	}

	return chosenFormat, admittedZoneA, admittedZoneB, fullPrompt, fullTokens, evidenceTokens, withheldByBudget, nil
}
