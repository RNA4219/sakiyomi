package planner

import (
	"context"
	"fmt"
	"sort"
	"strings"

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

// CanonicalSystemPreamble provides a deterministic, query-agnostic head anchor maximizing Turn-1..N prefix reuse.
const CanonicalSystemPreamble = "You are a precise grounded reasoning assistant. Answer strictly from the provided versioned evidence records, preserving exact numbers, units, negations, temporal validity intervals, and active exceptions. If the evidence is insufficient, state ABSTAIN."

// EquivalenceGroup groups indivisible rule->exception and chronological chains whose internal relative order
// must NEVER be inverted during KV prefix-trie reordering.
type EquivalenceGroup struct {
	GroupKey   string             `json:"group_key"`
	Records    []store.FactRecord `json:"records"`
	Volatility float64            `json:"volatility"`
	MaxScore   float64            `json:"max_score"`
	IsImmutableZoneA bool         `json:"is_immutable_zone_a"`
}

// BuildEquivalenceGroups partitions closed facts into indivisible semantic groups preserving:
// (1) chronological ValidFrom ascending order for revisions of the same (Entity, Attribute), and
// (2) base rule -> mandatory exception order (`ExceptionOf` / `DependsOn`),
// so permuting groups to match live KV prefix trees can NEVER corrupt temporal or defeasible truth.
func BuildEquivalenceGroups(records []store.FactRecord, scoreByDigest map[string]float64) []EquivalenceGroup {
	if len(records) == 0 {
		return nil
	}
	byID := make(map[string][]store.FactRecord)
	for _, r := range records {
		byID[r.FactID] = append(byID[r.FactID], r)
	}

	// Union records sharing (Entity, Attribute) timeline OR ExceptionOf/DependsOn links.
	parent := make([]int, len(records))
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(x int) int {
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

	groups := make([]EquivalenceGroup, 0, len(buckets))
	for _, members := range buckets {
		// Inside each equivalence group, enforce base-before-exception AND chronological ValidFrom ascending!
		sort.SliceStable(members, func(i, j int) bool {
			a, b := members[i], members[j]
			if b.ExceptionOf == a.FactID {
				return true
			}
			if a.ExceptionOf == b.FactID {
				return false
			}
			if a.ValidFrom != b.ValidFrom {
				return a.ValidFrom < b.ValidFrom
			}
			if a.KnownSeq != b.KnownSeq {
				return a.KnownSeq < b.KnownSeq
			}
			return a.RevisionDigest < b.RevisionDigest
		})

		maxVol := 0.0
		maxSc := 0.0
		var digests []string
		for _, m := range members {
			if m.Volatility > maxVol {
				maxVol = m.Volatility
			}
			if scoreByDigest != nil {
				if sc := scoreByDigest[m.RevisionDigest]; sc > maxSc {
					maxSc = sc
				}
			}
			digests = append(digests, m.RevisionDigest)
		}
		groups = append(groups, EquivalenceGroup{
			GroupKey:         strings.Join(digests, "+"),
			Records:          members,
			Volatility:       maxVol,
			MaxScore:         maxSc,
			IsImmutableZoneA: maxVol <= 0.35,
		})
	}
	return groups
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

// RenderGroupRecord serializes a single FactRecord without rank-dependent headers (preserving KV block identity).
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
		exTag = " exc_of=" + r.ExceptionOf
	}

	switch format {
	case FormatHeaderTSV:
		clean := func(s string) string {
			return strings.ReplaceAll(strings.ReplaceAll(s, "\t", " "), "\n", " ")
		}
		return fmt.Sprintf("%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s",
			clean(r.FactID), clean(r.Entity), clean(r.Attribute), pol, clean(valUnit), vSpan, clean(r.ExceptionOf), rev12)
	case FormatCompactProse:
		neg := ""
		if r.Polarity < 0 {
			neg = "[PROHIBITED/NEGATED] "
		}
		body := ""
		if r.Body != "" {
			body = " (" + r.Body + ")"
		}
		return fmt.Sprintf("- [%s@%s valid=%s%s] %s %s: %s%s%s",
			r.FactID, rev12, vSpan, exTag, r.Entity, r.Attribute, neg, valUnit, body)
	case FormatFactDSL:
		fallthrough
	default:
		extra := ""
		if r.Body != "" {
			extra = "|" + strings.ReplaceAll(r.Body, "\n", " ")
		}
		return fmt.Sprintf("@F %s|%s|%s|%s|%s|%s%s|rev:%s%s",
			r.FactID, r.Entity, r.Attribute, pol, valUnit, vSpan, exTag, rev12, extra)
	}
}

// RenderTwoZonePrompt renders Zone A (immutable canonical prefix slots) + Zone B (adaptive delta tail) + Query.
func RenderTwoZonePrompt(zoneA, zoneB []EquivalenceGroup, query string, format RenderFormat) (evidenceOnly string, fullPrompt string) {
	var sbEv strings.Builder
	if format == FormatHeaderTSV && (len(zoneA)+len(zoneB)) > 0 {
		sbEv.WriteString("id\tentity\tattr\tpol\tvalue\tvalid\texc_of\trev\n")
	}
	if len(zoneA) > 0 {
		sbEv.WriteString("[ZONE_A:CANONICAL_PREFIX]\n")
		for _, g := range zoneA {
			for _, r := range g.Records {
				sbEv.WriteString(RenderGroupRecord(r, format))
				sbEv.WriteByte('\n')
			}
		}
	}
	if len(zoneB) > 0 {
		sbEv.WriteString("[ZONE_B:ADAPTIVE_DELTA]\n")
		for _, g := range zoneB {
			for _, r := range g.Records {
				sbEv.WriteString(RenderGroupRecord(r, format))
				sbEv.WriteByte('\n')
			}
		}
	}
	evidenceOnly = sbEv.String()

	var sbFull strings.Builder
	sbFull.WriteString(CanonicalSystemPreamble)
	sbFull.WriteString("\n\n")
	if evidenceOnly != "" {
		sbFull.WriteString(evidenceOnly)
		sbFull.WriteByte('\n')
	}
	sbFull.WriteString("[QUERY]\n")
	sbFull.WriteString(strings.TrimSpace(query))
	fullPrompt = sbFull.String()
	return evidenceOnly, fullPrompt
}

// SelectOptimalFormatAndGroups fits indivisible EquivalenceGroups into evidenceBudgetTokens (-1 = Full)
// and chooses among FactDSL, Header-Once TSV, and Compact Prose by tokenizing the ENTIRE assembled prompt
// so BPE boundary merges across Zone A / Zone B / Query are accounted for exactly.
func SelectOptimalFormatAndGroups(
	ctx context.Context,
	rt connector.Runtime,
	tierMgr *kvtier.Manager,
	salt kvtier.ExecutionSalt,
	groups []EquivalenceGroup,
	query string,
	evidenceBudgetTokens int,
	requestedFormat RenderFormat,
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
	// Baseline prompt with zero evidence to measure exact query+preamble token floor on whole prompt.
	_, emptyPrompt := RenderTwoZonePrompt(nil, nil, query, FormatFactDSL)
	baseToks, err := rt.Tokenize(ctx, emptyPrompt, true)
	if err != nil {
		return "", nil, nil, "", nil, 0, nil, err
	}
	baseCount := len(baseToks)

	if evidenceBudgetTokens == 0 || len(groups) == 0 {
		var dropped []string
		for _, g := range groups {
			for _, r := range g.Records {
				dropped = append(dropped, r.FactID)
			}
		}
		return FormatFactDSL, nil, nil, emptyPrompt, baseToks, 0, dropped, nil
	}

	// Sort candidate groups for budget admission by descending relevance score (truth/coverage first, NEVER displacing required high-score facts for low-score warm noise!).
	ranked := append([]EquivalenceGroup(nil), groups...)
	sort.SliceStable(ranked, func(i, j int) bool {
		if ranked[i].MaxScore != ranked[j].MaxScore {
			return ranked[i].MaxScore > ranked[j].MaxScore
		}
		if ranked[i].Volatility != ranked[j].Volatility {
			return ranked[i].Volatility < ranked[j].Volatility
		}
		return ranked[i].GroupKey < ranked[j].GroupKey
	})

	candidates := []RenderFormat{requestedFormat}
	if requestedFormat == "" || requestedFormat == FormatAuto {
		candidates = []RenderFormat{FormatFactDSL, FormatHeaderTSV, FormatCompactProse}
	}

	bestAdmittedCount := -1
	bestNewPrefill := int(^uint(0) >> 1)
	bestTotalTok := int(^uint(0) >> 1)

	for _, fmtCand := range candidates {
		var zA, zB []EquivalenceGroup
		var dropped []string

		// Step 1: Partition & order Zone A groups to maximize live causal prefix LCP in kvtier while keeping indivisible group internals untouched!
		for _, g := range ranked {
			trialA := append([]EquivalenceGroup(nil), zA...)
			trialB := append([]EquivalenceGroup(nil), zB...)
			if g.IsImmutableZoneA {
				trialA = append(trialA, g)
				trialA = orderZoneAByLivePrefixTrie(ctx, rt, tierMgr, salt, trialA, query, fmtCand)
			} else {
				trialB = append(trialB, g)
			}
			_, trialFull := RenderTwoZonePrompt(trialA, trialB, query, fmtCand)
			trialToks, tErr := rt.Tokenize(ctx, trialFull, true)
			if tErr != nil {
				return "", nil, nil, "", nil, 0, nil, tErr
			}
			evTok := len(trialToks) - baseCount
			if evTok < 0 {
				evTok = 0
			}
			if evidenceBudgetTokens > 0 && evTok > evidenceBudgetTokens {
				// Fail closed on indivisible group: never inject half a rule without its exception!
				for _, r := range g.Records {
					dropped = append(dropped, r.FactID)
				}
				continue
			}
			zA, zB = trialA, trialB
		}

		_, candFull := RenderTwoZonePrompt(zA, zB, query, fmtCand)
		candToks, tErr := rt.Tokenize(ctx, candFull, true)
		if tErr != nil {
			return "", nil, nil, "", nil, 0, nil, tErr
		}
		admittedFacts := 0
		for _, g := range zA {
			admittedFacts += len(g.Records)
		}
		for _, g := range zB {
			admittedFacts += len(g.Records)
		}
		newPrefill := len(candToks)
		if tierMgr != nil {
			m := tierMgr.MatchBestPrefix(salt, candToks)
			bestReuse := m.L0ReusableTokens
			if m.L1ReusableTokens > bestReuse {
				bestReuse = m.L1ReusableTokens
			}
			if len(candToks)-bestReuse < newPrefill {
				newPrefill = len(candToks) - bestReuse
			}
		}

		if admittedFacts > bestAdmittedCount ||
			(admittedFacts == bestAdmittedCount && (newPrefill < bestNewPrefill || (newPrefill == bestNewPrefill && len(candToks) < bestTotalTok))) {
			bestAdmittedCount = admittedFacts
			bestNewPrefill = newPrefill
			bestTotalTok = len(candToks)
			chosenFormat = fmtCand
			admittedZoneA = zA
			admittedZoneB = zB
			fullPrompt = candFull
			fullTokens = candToks
			ev := len(candToks) - baseCount
			if ev < 0 {
				ev = 0
			}
			evidenceTokens = ev
			withheldByBudget = dropped
		}
	}

	return chosenFormat, admittedZoneA, admittedZoneB, fullPrompt, fullTokens, evidenceTokens, withheldByBudget, nil
}

// orderZoneAByLivePrefixTrie greedily places Zone A equivalence groups that extend a live L0/L1/L2 prefix first,
// falling back to ascending volatility + canonical GroupKey tie-break for cache-stable canonical slots.
func orderZoneAByLivePrefixTrie(
	ctx context.Context,
	rt connector.Runtime,
	tierMgr *kvtier.Manager,
	salt kvtier.ExecutionSalt,
	groups []EquivalenceGroup,
	query string,
	format RenderFormat,
) []EquivalenceGroup {
	if len(groups) <= 1 {
		return groups
	}
	// Canonical baseline sort: ascending volatility, then deterministic GroupKey.
	rem := append([]EquivalenceGroup(nil), groups...)
	sort.SliceStable(rem, func(i, j int) bool {
		if rem[i].Volatility != rem[j].Volatility {
			return rem[i].Volatility < rem[j].Volatility
		}
		return rem[i].GroupKey < rem[j].GroupKey
	})
	if tierMgr == nil || len(rem) > 8 {
		return rem
	}

	ordered := make([]EquivalenceGroup, 0, len(rem))
	for len(rem) > 0 {
		bestIdx := 0
		bestReuse := -1
		for i, cand := range rem {
			trial := append(append([]EquivalenceGroup(nil), ordered...), cand)
			_, p := RenderTwoZonePrompt(trial, nil, query, format)
			toks, err := rt.Tokenize(ctx, p, true)
			if err != nil {
				continue
			}
			m := tierMgr.MatchBestPrefix(salt, toks)
			reuse := m.L0ReusableTokens
			if m.L1ReusableTokens > reuse {
				reuse = m.L1ReusableTokens
			}
			if m.L2ReusableTokens > reuse {
				reuse = m.L2ReusableTokens
			}
			if reuse > bestReuse {
				bestReuse = reuse
				bestIdx = i
			}
		}
		ordered = append(ordered, rem[bestIdx])
		rem = append(rem[:bestIdx], rem[bestIdx+1:]...)
	}
	return ordered
}
