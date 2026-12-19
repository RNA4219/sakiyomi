package store

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
)

// FactRecord represents an immutable, content-addressed unit of knowledge or long-term memory.
// Text and deduplication are keyed strictly by RevisionDigest (never by mutable FactID in-place).
type FactRecord struct {
	FactID          string   `json:"fact_id"`
	RevisionDigest  string   `json:"revision_digest"`
	Entity          string   `json:"entity"`
	Attribute       string   `json:"attribute"`
	Value           string   `json:"value"`
	Unit            string   `json:"unit,omitempty"`
	Polarity        int      `json:"polarity"` // +1 affirmative, -1 negative/prohibition
	Body            string   `json:"body,omitempty"`
	Scope           string   `json:"scope"`
	ValidFrom       int64    `json:"valid_from"`
	ValidTo         int64    `json:"valid_to"` // 0 means open-ended [ValidFrom, +inf)
	KnownSeq        uint64   `json:"known_seq"`
	RetractedAtSeq  uint64   `json:"retracted_at_seq,omitempty"` // 0 means active
	ExceptionOf     string   `json:"exception_of,omitempty"`     // base FactID qualified by this exception
	DependsOn       []string `json:"depends_on,omitempty"`
	RelatedEntities []string `json:"related_entities,omitempty"`
	Volatility      float64  `json:"volatility"` // [0..1]: 0 = static policy/spec, 1 = transient scratch
	AccessCount     uint64   `json:"access_count,omitempty"`
}

func putLenStr(h interface{ Write([]byte) (int, error) }, s string) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], uint32(len(s)))
	_, _ = h.Write(b[:])
	_, _ = h.Write([]byte(s))
}

func putU64(h interface{ Write([]byte) (int, error) }, v uint64) {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], v)
	_, _ = h.Write(b[:])
}

// ComputeRevisionDigest computes a collision-free length-prefixed SHA-256 over all semantic, temporal, & scope fields.
func (f *FactRecord) ComputeRevisionDigest() string {
	if f.Polarity == 0 {
		f.Polarity = 1
	}
	if f.Scope == "" {
		f.Scope = "public"
	}
	deps := append([]string(nil), f.DependsOn...)
	sort.Strings(deps)
	rels := append([]string(nil), f.RelatedEntities...)
	sort.Strings(rels)

	h := sha256.New()
	h.Write([]byte("sakiyomi:fact-rev:v2\x00"))
	putLenStr(h, f.FactID)
	putLenStr(h, f.Entity)
	putLenStr(h, f.Attribute)
	putLenStr(h, f.Value)
	putLenStr(h, f.Unit)
	putU64(h, uint64(int64(f.Polarity)))
	putLenStr(h, f.Body)
	putLenStr(h, f.Scope)
	putU64(h, uint64(f.ValidFrom))
	putU64(h, uint64(f.ValidTo))
	putU64(h, f.KnownSeq)
	putU64(h, f.RetractedAtSeq)
	putLenStr(h, f.ExceptionOf)
	putU64(h, uint64(len(deps)))
	for _, d := range deps {
		putLenStr(h, d)
	}
	putU64(h, uint64(len(rels)))
	for _, r := range rels {
		putLenStr(h, r)
	}
	sum := h.Sum(nil)
	f.RevisionDigest = hex.EncodeToString(sum[:16])
	return f.RevisionDigest
}

// HasHistoricalTimelineIntent deterministically detects queries asking about prior/historical revisions
// while avoiding English substring false positives (e.g. "beforehand" vs word "before").
func HasHistoricalTimelineIntent(query string) bool {
	q := strings.ToLower(query)
	jaMarkers := []string{
		"変更前", "以前", "前任", "過去", "履歴", "旧担当", "旧値", "旧版", "旧設定", "元は", "もともと", "変遷",
	}
	for _, m := range jaMarkers {
		if strings.Contains(q, m) {
			return true
		}
	}
	enWords := map[string]bool{
		"before": true, "previous": true, "previously": true, "prior": true,
		"former": true, "historical": true, "history": true, "originally": true, "superseded": true,
	}
	cur := make([]rune, 0, 16)
	for _, r := range q {
		if unicode.IsLetter(r) {
			cur = append(cur, r)
		} else if len(cur) > 0 {
			if enWords[string(cur)] {
				return true
			}
			cur = cur[:0]
		}
	}
	if len(cur) > 0 && enWords[string(cur)] {
		return true
	}
	return false
}

// VisibleAt evaluates exact bi-temporal [ValidFrom, ValidTo) x [KnownSeq, RetractedAtSeq) and live Scope visibility.
func (f FactRecord) VisibleAt(validAt int64, knownSeq uint64, allowedScopes map[string]bool) bool {
	if len(allowedScopes) > 0 && !allowedScopes[f.Scope] {
		return false
	}
	if knownSeq > 0 {
		if f.KnownSeq > knownSeq {
			return false
		}
		if f.RetractedAtSeq > 0 && f.RetractedAtSeq <= knownSeq {
			return false
		}
	} else if f.RetractedAtSeq > 0 {
		return false
	}
	if f.ValidTo > 0 && f.ValidTo <= f.ValidFrom {
		return false
	}
	if validAt > 0 {
		if f.ValidFrom > validAt {
			return false
		}
		if f.ValidTo > 0 && validAt >= f.ValidTo {
			return false
		}
	} else if validAt == 0 {
		if f.ValidTo > 0 {
			return false
		}
	}
	return true
}

func intervalsOverlap(aFrom, aTo, bFrom, bTo int64) bool {
	// ValidTo == 0 denotes +inf.
	aEnd := aTo
	if aEnd == 0 {
		aEnd = math.MaxInt64
	}
	bEnd := bTo
	if bEnd == 0 {
		bEnd = math.MaxInt64
	}
	if aEnd <= aFrom || bEnd <= bFrom {
		return false
	}
	return aFrom < bEnd && bFrom < aEnd
}

// SemanticRenderSignature returns a collision-free length-prefixed SHA-256 signature for Salsa-style early cutoff:
// covers ALL rendered fields, security Scope, ExceptionOf, DependsOn, RelatedEntities, and Zone-A/B partition class.
// Only pure audit metadata (KnownSeq, AccessCount, sub-threshold Volatility tweaks) hits early cutoff!
func (f FactRecord) SemanticRenderSignature() string {
	pol := int64(1)
	if f.Polarity < 0 {
		pol = -1
	}
	scope := f.Scope
	if scope == "" {
		scope = "public"
	}
	zoneClass := "B"
	if f.Volatility <= 0.35 {
		zoneClass = "A"
	}
	deps := append([]string(nil), f.DependsOn...)
	sort.Strings(deps)
	rels := append([]string(nil), f.RelatedEntities...)
	sort.Strings(rels)

	h := sha256.New()
	h.Write([]byte("sakiyomi:salsa-sig:v2\x00"))
	putLenStr(h, f.FactID)
	putLenStr(h, f.Entity)
	putLenStr(h, f.Attribute)
	putU64(h, uint64(pol))
	putLenStr(h, f.Value)
	putLenStr(h, f.Unit)
	putU64(h, uint64(f.ValidFrom))
	putU64(h, uint64(f.ValidTo))
	putLenStr(h, f.Body)
	putLenStr(h, scope)
	putLenStr(h, f.ExceptionOf)
	putLenStr(h, zoneClass)
	putU64(h, uint64(len(deps)))
	for _, d := range deps {
		putLenStr(h, d)
	}
	putU64(h, uint64(len(rels)))
	for _, r := range rels {
		putLenStr(h, r)
	}
	return hex.EncodeToString(h.Sum(nil)[:16])
}

// MemoryLedger manages append-only bi-temporal revisions, exception closure, and associative graph recall.
type MemoryLedger struct {
	Records []FactRecord `json:"records"`
}

// ContentDigest computes a fast 16-byte SHA-256 digest over all ordered RevisionDigests in the ledger
// so `MmapIndex` can detect out-of-band `ledger.jsonl` mutations in O(N) digest check without stale reads.
func (l *MemoryLedger) ContentDigest() [16]byte {
	h := sha256.New()
	h.Write([]byte("sakiyomi:ledger-digest:v2\x00"))
	if l != nil {
		putU64(h, uint64(len(l.Records)))
		for i := range l.Records {
			rd := l.Records[i].RevisionDigest
			if rd == "" {
				cp := l.Records[i]
				rd = cp.ComputeRevisionDigest()
			}
			putLenStr(h, rd)
			putU64(h, l.Records[i].RetractedAtSeq)
		}
	}
	var out [16]byte
	copy(out[:], h.Sum(nil)[:16])
	return out
}

// LoadLedger reads a JSONL fact ledger from disk (returning an empty ledger if the file does not yet exist).
func LoadLedger(path string) (*MemoryLedger, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return &MemoryLedger{}, nil
		}
		return nil, err
	}
	lines := strings.Split(string(raw), "\n")
	var recs []FactRecord
	for _, ln := range lines {
		ln = strings.TrimSpace(ln)
		if ln == "" {
			continue
		}
		var r FactRecord
		if err := json.Unmarshal([]byte(ln), &r); err != nil {
			return nil, fmt.Errorf("store: decode ledger line: %w", err)
		}
		if r.RevisionDigest == "" {
			r.ComputeRevisionDigest()
		}
		recs = append(recs, r)
	}
	return &MemoryLedger{Records: recs}, nil
}

// SaveLedger atomically persists the ledger in JSONL format.
func (l *MemoryLedger) SaveLedger(path string) error {
	var sb strings.Builder
	for i := range l.Records {
		if l.Records[i].RevisionDigest == "" {
			l.Records[i].ComputeRevisionDigest()
		}
		b, err := json.Marshal(l.Records[i])
		if err != nil {
			return err
		}
		sb.Write(b)
		sb.WriteByte('\n')
	}
	return AtomicWriteFile(path, []byte(sb.String()), 0o644)
}

// AtomicWriteFile fsyncs data to a unique temporary file in the target directory and atomically renames it over path.
// It NEVER performs a destructive pre-unlink (`os.Remove(path)`) before `os.Rename`, preventing data loss if `path` is mapped on Windows!
func AtomicWriteFile(path string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(path)+".staging-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	_ = os.Chmod(tmpName, perm)
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

// Ingest appends or supersedes a fact revision using full Allen interval splitting across ALL overlapping active slices.
func (l *MemoryLedger) Ingest(rec FactRecord) (added FactRecord, renderMutated bool, supersededDigest string) {
	var maxSeq uint64
	for i := range l.Records {
		if l.Records[i].KnownSeq > maxSeq {
			maxSeq = l.Records[i].KnownSeq
		}
		if l.Records[i].RetractedAtSeq > maxSeq {
			maxSeq = l.Records[i].RetractedAtSeq
		}
	}
	if rec.KnownSeq <= maxSeq {
		rec.KnownSeq = maxSeq + 1
	}
	if rec.Polarity == 0 {
		rec.Polarity = 1
	}
	if rec.Scope == "" {
		rec.Scope = "public"
	}

	origLen := len(l.Records)
	var splitRemainders []FactRecord
	for i := 0; i < origLen; i++ {
		prev := &l.Records[i]
		if prev.FactID != rec.FactID || prev.RetractedAtSeq != 0 {
			continue
		}
		if !intervalsOverlap(prev.ValidFrom, prev.ValidTo, rec.ValidFrom, rec.ValidTo) {
			continue
		}
		if supersededDigest == "" {
			supersededDigest = prev.RevisionDigest
		}
		if prev.SemanticRenderSignature() != rec.SemanticRenderSignature() {
			renderMutated = true
		}

		// Retract overlapping active interval as of rec.KnownSeq and emit non-overlapping Allen remainders!
		prev.RetractedAtSeq = rec.KnownSeq

		// 1. Left remainder: [prev.ValidFrom, rec.ValidFrom)
		if prev.ValidFrom < rec.ValidFrom {
			left := *prev
			left.RetractedAtSeq = 0
			left.ValidTo = rec.ValidFrom
			left.KnownSeq = rec.KnownSeq
			left.ComputeRevisionDigest()
			splitRemainders = append(splitRemainders, left)
		}
		// 2. Right remainder when new update has a finite upper bound `rec.ValidTo > 0`: [rec.ValidTo, prev.ValidTo)
		if rec.ValidTo > 0 && (prev.ValidTo == 0 || prev.ValidTo > rec.ValidTo) {
			right := *prev
			right.RetractedAtSeq = 0
			right.ValidFrom = rec.ValidTo
			right.KnownSeq = rec.KnownSeq
			right.ComputeRevisionDigest()
			splitRemainders = append(splitRemainders, right)
		}
	}
	if supersededDigest == "" {
		renderMutated = true
	}
	l.Records = append(l.Records, splitRemainders...)
	rec.ComputeRevisionDigest()
	l.Records = append(l.Records, rec)
	return rec, renderMutated, supersededDigest
}

// ClosureResult holds the dependency-closed, scope-safe evidence bundle and associative expansion notes.
type ClosureResult struct {
	Selected         []FactRecord       `json:"selected"`
	WithheldBaseIDs  []string           `json:"withheld_base_ids,omitempty"`
	AssociativeAdded []string           `json:"associative_added,omitempty"`
	EffectiveScores  map[string]float64 `json:"effective_scores,omitempty"`
}

// ExpandClosureAndAssociative enforces strict transitive exception/dependency closure `Closure(S) <= S`
// via fixed-point reachability + backward withholding propagation (preventing transitive `A -> B -> hidden_exc` leaks,
// orphan exceptions without visible base rules, multi-slice timeline overwrites, and Go map score non-determinism).
func (l *MemoryLedger) ExpandClosureAndAssociative(
	seedDocIndices []int,
	callerScores map[int]float64,
	validAt int64,
	knownSeq uint64,
	allowedScopes map[string]bool,
	maxAssociativeHops int,
) ClosureResult {
	scores := make(map[int]float64, len(callerScores)+16)
	for k, v := range callerScores {
		scores[k] = v
	}

	visibleByFactID := make(map[string][]int)
	globalByFactID := make(map[string][]int)
	exceptionsByBaseGlobal := make(map[string][]int)
	entityToVisible := make(map[string][]int)

	for idx, rec := range l.Records {
		if rec.VisibleAt(validAt, knownSeq, nil) {
			globalByFactID[rec.FactID] = append(globalByFactID[rec.FactID], idx)
			if rec.ExceptionOf != "" {
				exceptionsByBaseGlobal[rec.ExceptionOf] = append(exceptionsByBaseGlobal[rec.ExceptionOf], idx)
			}
		}
		if rec.VisibleAt(validAt, knownSeq, allowedScopes) {
			visibleByFactID[rec.FactID] = append(visibleByFactID[rec.FactID], idx)
			if rec.Entity != "" {
				ek := strings.ToLower(rec.Entity)
				entityToVisible[ek] = append(entityToVisible[ek], idx)
			}
		}
	}

	// Step 1: Forward reachability over visible seeds + DependsOn + ExceptionOf + visible Exceptions (+ 1-hop associative peers).
	candidateIdx := make(map[int]bool)
	withheldSet := make(map[string]bool)
	assocSet := make(map[string]bool)

	queue := make([]int, 0, len(seedDocIndices)*2)
	for _, sIdx := range seedDocIndices {
		if sIdx >= 0 && sIdx < len(l.Records) {
			if l.Records[sIdx].VisibleAt(validAt, knownSeq, allowedScopes) {
				queue = append(queue, sIdx)
			} else if l.Records[sIdx].VisibleAt(validAt, knownSeq, nil) {
				withheldSet[l.Records[sIdx].FactID] = true
			}
		}
	}

	expandGraph := func(q []int) {
		for len(q) > 0 {
			idx := q[0]
			q = q[1:]
			if idx < 0 || idx >= len(l.Records) || candidateIdx[idx] {
				continue
			}
			rec := l.Records[idx]
			if !rec.VisibleAt(validAt, knownSeq, allowedScopes) {
				continue
			}
			candidateIdx[idx] = true

			// Pull visible DependsOn targets
			for _, depID := range rec.DependsOn {
				visDeps := visibleByFactID[depID]
				for _, dIdx := range visDeps {
					if !candidateIdx[dIdx] {
						q = append(q, dIdx)
					}
					if scores[dIdx] < scores[idx]*0.95 {
						scores[dIdx] = scores[idx] * 0.95
					}
				}
			}
			// Pull visible base rule if rec is an exception
			if rec.ExceptionOf != "" {
				for _, bIdx := range visibleByFactID[rec.ExceptionOf] {
					if intervalsOverlap(rec.ValidFrom, rec.ValidTo, l.Records[bIdx].ValidFrom, l.Records[bIdx].ValidTo) {
						if !candidateIdx[bIdx] {
							q = append(q, bIdx)
						}
						if scores[bIdx] < scores[idx]*0.98 {
							scores[bIdx] = scores[idx] * 0.98
						}
					}
				}
			}
			// Pull visible temporally-overlapping exceptions of rec
			for _, exIdx := range exceptionsByBaseGlobal[rec.FactID] {
				exRec := l.Records[exIdx]
				if !intervalsOverlap(rec.ValidFrom, rec.ValidTo, exRec.ValidFrom, exRec.ValidTo) {
					continue
				}
				if exRec.VisibleAt(validAt, knownSeq, allowedScopes) {
					if !candidateIdx[exIdx] {
						q = append(q, exIdx)
					}
					if scores[exIdx] < scores[idx]*0.99 {
						scores[exIdx] = scores[idx] * 0.99
					}
				}
			}
		}
	}

	expandGraph(queue)

	// Optional deterministic 1-hop associative expansion (sorted by doc index so score assignment is 100% deterministic!).
	if maxAssociativeHops > 0 && len(candidateIdx) > 0 {
		seedSnap := make([]int, 0, len(candidateIdx))
		for idx := range candidateIdx {
			seedSnap = append(seedSnap, idx)
		}
		sort.Ints(seedSnap)

		var assocQueue []int
		for _, idx := range seedSnap {
			rec := l.Records[idx]
			baseScore := scores[idx]
			if baseScore <= 0 {
				baseScore = 1.0
			}
			rels := append([]string(nil), rec.RelatedEntities...)
			sort.Strings(rels)
			for _, relEnt := range rels {
				for _, peerIdx := range entityToVisible[strings.ToLower(relEnt)] {
					peer := l.Records[peerIdx]
					decay := math.Exp(-0.15 * peer.Volatility)
					candScore := baseScore * 0.45 * decay
					if candScore > scores[peerIdx] {
						scores[peerIdx] = candScore
					}
					if !candidateIdx[peerIdx] {
						assocSet[peer.FactID] = true
						assocQueue = append(assocQueue, peerIdx)
					}
				}
			}
		}
		expandGraph(assocQueue)
	}

	// Step 2: Fixed-point backward pruning: remove any candidate idx that violates:
	//   (a) Cross-scope exception lock: has an active temporally-overlapping exception in an unauthorized scope.
	//   (b) Dependency closure: any DependsOn FactID has zero surviving candidates in `candidateIdx`.
	//   (c) Base-rule closure: ExceptionOf != "" has zero surviving overlapping base candidates in `candidateIdx`.
	changed := true
	for changed {
		changed = false
		curList := make([]int, 0, len(candidateIdx))
		for idx := range candidateIdx {
			curList = append(curList, idx)
		}
		sort.Ints(curList)

		survivingByFactID := make(map[string][]int, len(curList))
		for _, idx := range curList {
			survivingByFactID[l.Records[idx].FactID] = append(survivingByFactID[l.Records[idx].FactID], idx)
		}

		for _, idx := range curList {
			rec := l.Records[idx]
			reject := false

			// (a) Hidden cross-scope exception overlapping rec's valid interval
			for _, exIdx := range exceptionsByBaseGlobal[rec.FactID] {
				exRec := l.Records[exIdx]
				if !intervalsOverlap(rec.ValidFrom, rec.ValidTo, exRec.ValidFrom, exRec.ValidTo) {
					continue
				}
				if !exRec.VisibleAt(validAt, knownSeq, allowedScopes) || !candidateIdx[exIdx] {
					reject = true
					break
				}
			}

			// (b) Missing or withheld DependsOn target
			if !reject {
				for _, depID := range rec.DependsOn {
					if len(survivingByFactID[depID]) == 0 {
						reject = true
						break
					}
				}
			}

			// (c) Orphan exception whose base rule is missing or withheld
			if !reject && rec.ExceptionOf != "" {
				hasSurvivingBase := false
				for _, bIdx := range survivingByFactID[rec.ExceptionOf] {
					if intervalsOverlap(rec.ValidFrom, rec.ValidTo, l.Records[bIdx].ValidFrom, l.Records[bIdx].ValidTo) {
						hasSurvivingBase = true
						break
					}
				}
				if !hasSurvivingBase {
					reject = true
				}
			}

			if reject {
				delete(candidateIdx, idx)
				delete(assocSet, rec.FactID)
				withheldSet[rec.FactID] = true
				changed = true
			}
		}
	}

	indices := make([]int, 0, len(candidateIdx))
	for idx := range candidateIdx {
		indices = append(indices, idx)
	}
	sort.Slice(indices, func(i, j int) bool {
		si, sj := scores[indices[i]], scores[indices[j]]
		if math.Abs(si-sj) > 1e-9 {
			return si > sj
		}
		return l.Records[indices[i]].RevisionDigest < l.Records[indices[j]].RevisionDigest
	})

	out := make([]FactRecord, 0, len(indices))
	effScores := make(map[string]float64, len(indices))
	for _, idx := range indices {
		rec := l.Records[idx]
		out = append(out, rec)
		if sc := scores[idx]; sc > effScores[rec.RevisionDigest] {
			effScores[rec.RevisionDigest] = sc
		}
	}
	withheld := make([]string, 0, len(withheldSet))
	for id := range withheldSet {
		withheld = append(withheld, id)
	}
	sort.Strings(withheld)

	assocAdded := make([]string, 0, len(assocSet))
	for id := range assocSet {
		assocAdded = append(assocAdded, id)
	}
	sort.Strings(assocAdded)

	return ClosureResult{
		Selected:         out,
		WithheldBaseIDs:  withheld,
		AssociativeAdded: assocAdded,
		EffectiveScores:  effScores,
	}
}
