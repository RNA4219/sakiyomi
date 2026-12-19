package store

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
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

// ComputeRevisionDigest computes a deterministic domain-separated SHA-256 over all semantic & scope fields.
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
	h.Write([]byte("sakiyomi:fact-rev:v1\x00"))
	fmt.Fprintf(h, "%s\x00%s\x00%s\x00%s\x00%s\x00%d\x00%s\x00%s\x00%d\x00%d\x00%d\x00%d\x00%s\x00%s\x00%s",
		f.FactID, f.Entity, f.Attribute, f.Value, f.Unit, f.Polarity, f.Body, f.Scope,
		f.ValidFrom, f.ValidTo, f.KnownSeq, f.RetractedAtSeq, f.ExceptionOf,
		strings.Join(deps, ","), strings.Join(rels, ","))
	sum := h.Sum(nil)
	f.RevisionDigest = hex.EncodeToString(sum[:16])
	return f.RevisionDigest
}

// HasHistoricalTimelineIntent deterministically detects queries asking about prior/historical revisions
// (e.g. "変更前は誰か", "以前の担当", "previous owner before change") without ML router overhead.
func HasHistoricalTimelineIntent(query string) bool {
	q := strings.ToLower(query)
	markers := []string{
		"変更前", "以前", "前任", "過去", "履歴", "旧", "元は", "もともと", "変遷",
		"before", "previous", "prior", "former", "historical", "history", "originally", "superseded",
	}
	for _, m := range markers {
		if strings.Contains(q, m) {
			return true
		}
	}
	return false
}

// VisibleAt evaluates exact bi-temporal [ValidFrom, ValidTo) x [KnownSeq, RetractedAtSeq) and live Scope visibility.
// Convention for validAt:
//   - validAt > 0: point-in-time query `ValidFrom <= validAt < ValidTo` (or `ValidTo == 0`).
//   - validAt == 0: current/latest open-ended truth (`ValidTo == 0`).
//   - validAt < 0: full timeline across both historical (`ValidTo > 0`) and current (`ValidTo == 0`) slices.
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
	} else {
		// validAt < 0: timeline mode includes all non-degenerate intervals
		if f.ValidTo > 0 && f.ValidTo <= f.ValidFrom {
			return false
		}
	}
	return true
}

// SemanticRenderSignature returns a canonical text signature for Salsa-style early cutoff:
// metadata-only changes that do not alter rendered model tokens do not invalidate KV prefixes.
func (f FactRecord) SemanticRenderSignature() string {
	pol := "+"
	if f.Polarity < 0 {
		pol = "-"
	}
	return fmt.Sprintf("%s|%s|%s|%s|%s|%s|%d|%d|%s",
		f.FactID, f.Entity, f.Attribute, pol, f.Value, f.Unit, f.ValidFrom, f.ValidTo, f.Body)
}

// MemoryLedger manages append-only bi-temporal revisions, exception closure, and associative graph recall.
type MemoryLedger struct {
	Records []FactRecord `json:"records"`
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

// AtomicWriteFile writes data via a unique temporary file in the target directory and atomically replaces path.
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
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	_ = os.Chmod(tmpName, perm)
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(path)
		if err2 := os.Rename(tmpName, path); err2 != nil {
			_ = os.Remove(tmpName)
			return err2
		}
	}
	return nil
}

// Ingest appends or supersedes a fact revision using immutable bi-temporal interval splitting (never overwriting in-place).
func (l *MemoryLedger) Ingest(rec FactRecord) (added FactRecord, renderMutated bool, supersededDigest string) {
	if rec.KnownSeq == 0 {
		rec.KnownSeq = uint64(len(l.Records) + 1)
	}
	if rec.Polarity == 0 {
		rec.Polarity = 1
	}
	if rec.Scope == "" {
		rec.Scope = "public"
	}

	// Locate latest active revision of the same FactID to perform clean bi-temporal interval splitting.
	for i := len(l.Records) - 1; i >= 0; i-- {
		prev := &l.Records[i]
		if prev.FactID == rec.FactID && prev.RetractedAtSeq == 0 {
			supersededDigest = prev.RevisionDigest
			prevSig := prev.SemanticRenderSignature()
			newSig := rec.SemanticRenderSignature()
			renderMutated = prevSig != newSig

			if rec.ValidFrom > prev.ValidFrom && (prev.ValidTo == 0 || prev.ValidTo > rec.ValidFrom) {
				// Split valid-time interval: retract unbounded old revision as of rec.KnownSeq and emit bounded historical slice.
				historical := *prev
				historical.ValidTo = rec.ValidFrom
				historical.KnownSeq = rec.KnownSeq
				historical.ComputeRevisionDigest()
				prev.RetractedAtSeq = rec.KnownSeq
				l.Records = append(l.Records, historical)
			} else {
				prev.RetractedAtSeq = rec.KnownSeq
			}
			break
		}
	}
	if supersededDigest == "" {
		renderMutated = true
	}
	rec.ComputeRevisionDigest()
	l.Records = append(l.Records, rec)
	return rec, renderMutated, supersededDigest
}

// ClosureResult holds the dependency-closed, scope-safe evidence bundle and associative expansion notes.
type ClosureResult struct {
	Selected         []FactRecord `json:"selected"`
	WithheldBaseIDs  []string     `json:"withheld_base_ids,omitempty"`
	AssociativeAdded []string     `json:"associative_added,omitempty"`
}

// ExpandClosureAndAssociative enforces exception/dependency closure Closure(S) <= S (withholding any base rule
// whose active mandatory exception resides in an unauthorized scope!) and adds 1-hop associative entity peers.
func (l *MemoryLedger) ExpandClosureAndAssociative(
	seedDocIndices []int,
	callerScores map[int]float64,
	validAt int64,
	knownSeq uint64,
	allowedScopes map[string]bool,
	maxAssociativeHops int,
) ClosureResult {
	// Clone callerScores so concurrent readers sharing a score map never trigger data races.
	var scores map[int]float64
	if callerScores != nil {
		scores = make(map[int]float64, len(callerScores)+8)
		for k, v := range callerScores {
			scores[k] = v
		}
	}
	// Index active revisions at (validAt, knownSeq) both globally (to detect cross-scope exceptions!) and within allowedScopes.
	activeVisibleByFactID := make(map[string]int)
	exceptionsByBaseGlobal := make(map[string][]int)
	entityToVisible := make(map[string][]int)

	for idx, rec := range l.Records {
		// Check temporal visibility ignoring scope first to detect cross-scope mandatory exceptions.
		if rec.VisibleAt(validAt, knownSeq, nil) && rec.ExceptionOf != "" {
			exceptionsByBaseGlobal[rec.ExceptionOf] = append(exceptionsByBaseGlobal[rec.ExceptionOf], idx)
		}
		if rec.VisibleAt(validAt, knownSeq, allowedScopes) {
			activeVisibleByFactID[rec.FactID] = idx
			if rec.Entity != "" {
				ek := strings.ToLower(rec.Entity)
				entityToVisible[ek] = append(entityToVisible[ek], idx)
			}
		}
	}

	chosenIdx := make(map[int]bool)
	var withheld []string
	queue := append([]int(nil), seedDocIndices...)

	for len(queue) > 0 {
		idx := queue[0]
		queue = queue[1:]
		if idx < 0 || idx >= len(l.Records) || chosenIdx[idx] {
			continue
		}
		rec := l.Records[idx]
		if !rec.VisibleAt(validAt, knownSeq, allowedScopes) {
			continue
		}

		// Cross-scope exception safety: if base rule has an active exception in another scope that caller cannot see,
		// withhold the base rule rather than delivering a half-truth with inverted polarity.
		blockedByHiddenException := false
		for _, exIdx := range exceptionsByBaseGlobal[rec.FactID] {
			exRec := l.Records[exIdx]
			if !exRec.VisibleAt(validAt, knownSeq, allowedScopes) {
				blockedByHiddenException = true
				break
			}
		}
		if blockedByHiddenException {
			withheld = append(withheld, rec.FactID)
			continue
		}

		// Verify all explicit DependsOn targets are visible before admitting rec.
		depsOK := true
		var depIndices []int
		for _, depID := range rec.DependsOn {
			dIdx, ok := activeVisibleByFactID[depID]
			if !ok {
				depsOK = false
				break
			}
			depIndices = append(depIndices, dIdx)
		}
		if !depsOK {
			withheld = append(withheld, rec.FactID)
			continue
		}

		chosenIdx[idx] = true
		// Enqueue mandatory dependencies and visible exceptions so Closure(S) <= S holds strictly.
		queue = append(queue, depIndices...)
		for _, exIdx := range exceptionsByBaseGlobal[rec.FactID] {
			if l.Records[exIdx].VisibleAt(validAt, knownSeq, allowedScopes) && !chosenIdx[exIdx] {
				queue = append(queue, exIdx)
				if scores != nil && scores[exIdx] < scores[idx] {
					scores[exIdx] = scores[idx] * 0.99
				}
			}
		}
		if rec.ExceptionOf != "" {
			if baseIdx, ok := activeVisibleByFactID[rec.ExceptionOf]; ok && !chosenIdx[baseIdx] {
				queue = append(queue, baseIdx)
			}
		}
	}

	// Optional 1-hop associative entity graph expansion with exponential temporal/access decay.
	var assocAdded []string
	if maxAssociativeHops > 0 {
		snapshotChosen := make([]int, 0, len(chosenIdx))
		for idx := range chosenIdx {
			snapshotChosen = append(snapshotChosen, idx)
		}
		for _, idx := range snapshotChosen {
			rec := l.Records[idx]
			baseScore := 1.0
			if scores != nil && scores[idx] > 0 {
				baseScore = scores[idx]
			}
			for _, relEnt := range rec.RelatedEntities {
				for _, peerIdx := range entityToVisible[strings.ToLower(relEnt)] {
					if chosenIdx[peerIdx] {
						continue
					}
					peer := l.Records[peerIdx]
					// Check peer isn't blocked by hidden exception.
					blocked := false
					for _, exIdx := range exceptionsByBaseGlobal[peer.FactID] {
						if !l.Records[exIdx].VisibleAt(validAt, knownSeq, allowedScopes) {
							blocked = true
							break
						}
					}
					if blocked {
						continue
					}
					chosenIdx[peerIdx] = true
					assocAdded = append(assocAdded, peer.FactID)
					if scores != nil {
						decay := math.Exp(-0.15 * peer.Volatility)
						scores[peerIdx] = baseScore * 0.45 * decay
					}
					// Also pull visible exceptions of associative peer!
					for _, exIdx := range exceptionsByBaseGlobal[peer.FactID] {
						if l.Records[exIdx].VisibleAt(validAt, knownSeq, allowedScopes) {
							chosenIdx[exIdx] = true
						}
					}
				}
			}
		}
	}

	out := make([]FactRecord, 0, len(chosenIdx))
	indices := make([]int, 0, len(chosenIdx))
	for idx := range chosenIdx {
		indices = append(indices, idx)
	}
	sort.Slice(indices, func(i, j int) bool {
		si, sj := 0.0, 0.0
		if scores != nil {
			si, sj = scores[indices[i]], scores[indices[j]]
		}
		if math.Abs(si-sj) > 1e-9 {
			return si > sj
		}
		return l.Records[indices[i]].RevisionDigest < l.Records[indices[j]].RevisionDigest
	})
	for _, idx := range indices {
		out = append(out, l.Records[idx])
	}
	sort.Strings(withheld)
	sort.Strings(assocAdded)
	return ClosureResult{
		Selected:         out,
		WithheldBaseIDs:  withheld,
		AssociativeAdded: assocAdded,
	}
}
