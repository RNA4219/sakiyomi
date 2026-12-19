package store

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

const (
	idxMagicV1        = "SKIDX001"
	idxMagicV2        = "SKIDX002"
	bmwBlockSize      = 128
	minFuseVocabTerms = 256
)

type indexManifest struct {
	Generation uint64 `json:"generation"`
	Filename   string `json:"filename"`
}

// WriteGenerationalIndex writes `index.skidx` atomically when unmapped, and falls back seamlessly to an immutable
// generation-numbered mmap segment (`index.<gen>.skidx` + `index.meta.json`) when an active Windows `mmap` reader
// (`sakiyomi rpc`) holds `index.skidx` open (`ERROR_USER_MAPPED_FILE` immunity without breaking single-file `index.skidx` workflows).
func WriteGenerationalIndex(workdir string, ledger *MemoryLedger) (string, error) {
	metaPath := filepath.Join(workdir, "index.meta.json")
	var meta indexManifest
	if raw, err := os.ReadFile(metaPath); err == nil {
		_ = json.Unmarshal(raw, &meta)
	}
	meta.Generation++

	primaryPath := filepath.Join(workdir, "index.skidx")
	if err := BuildIndexFile(primaryPath, ledger); err == nil {
		meta.Filename = "index.skidx"
		if mb, mErr := json.Marshal(meta); mErr == nil {
			_ = AtomicWriteFile(metaPath, mb, 0o644)
		}
		// Clean up any older fallback generation files that are no longer mapped.
		if entries, dErr := os.ReadDir(workdir); dErr == nil {
			for _, de := range entries {
				name := de.Name()
				if strings.HasPrefix(name, "index.") && strings.HasSuffix(name, ".skidx") && name != "index.skidx" {
					_ = os.Remove(filepath.Join(workdir, name))
				}
			}
		}
		return primaryPath, nil
	}

	// Primary `index.skidx` is actively memory-mapped on Windows: write a fresh generation file instead!
	genName := fmt.Sprintf("index.%06d.skidx", meta.Generation)
	genPath := filepath.Join(workdir, genName)
	if err := BuildIndexFile(genPath, ledger); err != nil {
		return "", err
	}
	meta.Filename = genName
	mb, err := json.Marshal(meta)
	if err != nil {
		return "", err
	}
	if err := AtomicWriteFile(metaPath, mb, 0o644); err != nil {
		return "", err
	}
	if entries, dErr := os.ReadDir(workdir); dErr == nil {
		for _, de := range entries {
			name := de.Name()
			if strings.HasPrefix(name, "index.") && strings.HasSuffix(name, ".skidx") && name != genName && name != "index.skidx" {
				_ = os.Remove(filepath.Join(workdir, name))
			}
		}
	}
	return genPath, nil
}

// ResolveActiveIndexPath locates the newest generational `.skidx` segment (falling back to `index.skidx`).
func ResolveActiveIndexPath(workdir string) string {
	metaPath := filepath.Join(workdir, "index.meta.json")
	if raw, err := os.ReadFile(metaPath); err == nil {
		var meta indexManifest
		if json.Unmarshal(raw, &meta) == nil && meta.Filename != "" && !strings.ContainsAny(meta.Filename, `/\:`) {
			cand := filepath.Join(workdir, meta.Filename)
			if _, stErr := os.Stat(cand); stErr == nil {
				return cand
			}
		}
	}
	return filepath.Join(workdir, "index.skidx")
}

// TokenizeBilingualCode splits English/ASCII identifiers (camelCase, snake_case, SKUs, numbers including 1-char suffixes)
// and Japanese/CJK scripts (character bigrams + script runs, splitting on `・`) without external NLP dependencies.
func TokenizeBilingualCode(text string) []string {
	if text == "" {
		return nil
	}
	var out []string
	var asciiBuf []rune
	var cjkBuf []rune

	flushASCII := func() {
		if len(asciiBuf) == 0 {
			return
		}
		raw := string(asciiBuf)
		lower := strings.ToLower(raw)
		out = append(out, lower)
		start := 0
		var segments []string
		for i := 1; i < len(asciiBuf); i++ {
			prev, cur := asciiBuf[i-1], asciiBuf[i]
			camel := unicode.IsLower(prev) && unicode.IsUpper(cur)
			numSplit := (unicode.IsLetter(prev) && unicode.IsDigit(cur)) || (unicode.IsDigit(prev) && unicode.IsLetter(cur))
			if camel || numSplit {
				segments = append(segments, strings.ToLower(string(asciiBuf[start:i])))
				start = i
			}
		}
		if start > 0 {
			segments = append(segments, strings.ToLower(string(asciiBuf[start:])))
			for idx, seg := range segments {
				if len(seg) >= 1 {
					out = append(out, seg)
				}
				// Also emit adjacent letter+digit SKU pairs such as "v1", "q8", "4o", "l0", "b512"
				if idx+1 < len(segments) && len(seg) <= 2 && len(segments[idx+1]) <= 4 {
					out = append(out, seg+segments[idx+1])
				}
			}
		}
		asciiBuf = asciiBuf[:0]
	}

	flushCJK := func() {
		if len(cjkBuf) == 0 {
			return
		}
		if len(cjkBuf) == 1 {
			out = append(out, string(cjkBuf))
		} else {
			if len(cjkBuf) <= 6 {
				out = append(out, string(cjkBuf))
			}
			for i := 0; i+1 < len(cjkBuf); i++ {
				out = append(out, string(cjkBuf[i:i+2]))
			}
		}
		cjkBuf = cjkBuf[:0]
	}

	for _, r := range text {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9'):
			flushCJK()
			asciiBuf = append(asciiBuf, r)
		case isCJKRune(r):
			flushASCII()
			cjkBuf = append(cjkBuf, r)
		default:
			flushASCII()
			flushCJK()
		}
	}
	flushASCII()
	flushCJK()
	return out
}

func isCJKRune(r rune) bool {
	if r == 0x30FB { // Katakana middle dot '・' acts as a token delimiter
		return false
	}
	return r == 0x3005 || // Ideographic iteration mark '々'
		(r >= 0x3040 && r <= 0x30FF) || // Hiragana & Katakana
		(r >= 0x4E00 && r <= 0x9FFF) || // CJK Unified Ideographs
		(r >= 0x3400 && r <= 0x4DBF) ||
		(r >= 0xAC00 && r <= 0xD7AF)
}

// EliasFanoList encodes a monotone non-decreasing uint32 docID sequence in <= log2(U/n)+2 bits/elem.
type EliasFanoList struct {
	Count    int
	Universe uint32
	LowWidth uint8
	LowBits  []byte
	HighBits []byte
}

// EncodeEliasFano compresses sorted non-decreasing uint32 values without uint32+1 wraparound.
func EncodeEliasFano(vals []uint32) EliasFanoList {
	n := len(vals)
	if n == 0 {
		return EliasFanoList{}
	}
	u64 := uint64(vals[n-1]) + 1
	var l uint8
	if u64 > uint64(n) {
		ratio := u64 / uint64(n)
		l = uint8(bits.Len64(ratio) - 1)
	}
	lowTotalBits := n * int(l)
	lowBytes := make([]byte, (lowTotalBits+7)/8)
	var mask uint32
	if l > 0 && l < 32 {
		mask = (uint32(1) << l) - 1
	} else if l >= 32 {
		mask = ^uint32(0)
	}

	maxHigh := int(uint64(vals[n-1])>>l) + n + 1
	highBytes := make([]byte, (maxHigh+7)/8)

	for i, v := range vals {
		if l > 0 {
			lowVal := v & mask
			bitPos := i * int(l)
			for b := 0; b < int(l); b++ {
				if (lowVal>>b)&1 == 1 {
					pos := bitPos + b
					lowBytes[pos>>3] |= 1 << (pos & 7)
				}
			}
		}
		highPos := int(uint64(v)>>l) + i
		highBytes[highPos>>3] |= 1 << (highPos & 7)
	}
	u32 := uint32(math.MaxUint32)
	if u64 <= math.MaxUint32 {
		u32 = uint32(u64)
	}
	return EliasFanoList{
		Count:    n,
		Universe: u32,
		LowWidth: l,
		LowBits:  lowBytes,
		HighBits: highBytes,
	}
}

// DecodeEliasFano losslessly reconstructs the uint32 posting sequence from an EliasFanoList.
func DecodeEliasFano(ef EliasFanoList) []uint32 {
	if ef.Count == 0 {
		return nil
	}
	out := make([]uint32, ef.Count)
	idx := 0
	totalHighBits := len(ef.HighBits) * 8
	for bitPos := 0; bitPos < totalHighBits && idx < ef.Count; bitPos++ {
		if (ef.HighBits[bitPos>>3]>>(bitPos&7))&1 == 1 {
			high := uint32(bitPos - idx)
			var low uint32
			if ef.LowWidth > 0 {
				lStart := idx * int(ef.LowWidth)
				for b := 0; b < int(ef.LowWidth); b++ {
					p := lStart + b
					if (ef.LowBits[p>>3]>>(p&7))&1 == 1 {
						low |= 1 << b
					}
				}
			}
			out[idx] = (high << ef.LowWidth) | low
			idx++
		}
	}
	return out
}

// BinaryFuse8 provides a compact ~9-bit/key static 3-wise XOR fingerprint filter (Graf & Lemire 2022)
// used strictly as a fast negative pre-check ahead of exact term-dictionary verification.
type BinaryFuse8 struct {
	Seed           uint64
	SegmentLen     uint32
	SegmentLenMask uint32
	SegmentCount   uint32
	Fingerprints   []uint8
}

// BuildBinaryFuse8 constructs an 8-bit fingerprint filter over distinct keys (returns empty if below break-even).
func BuildBinaryFuse8(keys []string) BinaryFuse8 {
	n := len(keys)
	if n < minFuseVocabTerms {
		return BinaryFuse8{}
	}
	segLen := uint32(1) << uint32(math.Max(4, math.Floor(math.Log(float64(n))/math.Log(3.33)+2.25)))
	if segLen < 16 {
		segLen = 16
	}
	arity := uint32(3)
	capSlots := uint32(math.Ceil(1.125*float64(n))) + 2*segLen
	segCount := (capSlots + segLen - 1) / segLen
	if segCount < arity {
		segCount = arity
	}
	totalSlots := segCount * segLen
	segCountLen := (segCount - arity + 1) * segLen

	for attempt := uint64(0); attempt < 16; attempt++ {
		seed := 0x9e3779b97f4a7c15 ^ (attempt * 0xbf58476d1ce4e5b9)
		count := make([]uint32, totalSlots)
		xorH := make([]uint64, totalSlots)
		seen := make(map[uint64]bool, n)
		dup := false
		for _, k := range keys {
			hk := mixHash64(k, seed)
			if seen[hk] {
				dup = true
				break
			}
			seen[hk] = true
			h0, h1, h2 := fuseLocations(hk, segLen, segLen-1, segCountLen)
			count[h0]++
			xorH[h0] ^= hk
			count[h1]++
			xorH[h1] ^= hk
			count[h2]++
			xorH[h2] ^= hk
		}
		if dup {
			continue
		}
		q := make([]uint32, 0, totalSlots)
		for i, c := range count {
			if c == 1 {
				q = append(q, uint32(i))
			}
		}
		type peeled struct {
			hash uint64
			slot uint32
		}
		stack := make([]peeled, 0, n)
		for len(q) > 0 {
			idx := q[len(q)-1]
			q = q[:len(q)-1]
			if count[idx] != 1 {
				continue
			}
			hk := xorH[idx]
			stack = append(stack, peeled{hash: hk, slot: idx})
			h0, h1, h2 := fuseLocations(hk, segLen, segLen-1, segCountLen)
			for _, loc := range [3]uint32{h0, h1, h2} {
				count[loc]--
				xorH[loc] ^= hk
				if count[loc] == 1 {
					q = append(q, loc)
				}
			}
		}
		if len(stack) == n {
			fp := make([]uint8, totalSlots)
			for i := len(stack) - 1; i >= 0; i-- {
				item := stack[i]
				fval := uint8(item.hash ^ (item.hash >> 32))
				if fval == 0 {
					fval = 1
				}
				h0, h1, h2 := fuseLocations(item.hash, segLen, segLen-1, segCountLen)
				other := fp[h0] ^ fp[h1] ^ fp[h2] ^ fp[item.slot]
				fp[item.slot] = fval ^ other
			}
			return BinaryFuse8{
				Seed:           seed,
				SegmentLen:     segLen,
				SegmentLenMask: segLen - 1,
				SegmentCount:   segCount,
				Fingerprints:   fp,
			}
		}
	}
	return BinaryFuse8{}
}

// MayContain returns false when term is guaranteed absent (0% false negatives) and true when dictionary check is needed.
func (bf BinaryFuse8) MayContain(term string) bool {
	if len(bf.Fingerprints) == 0 || bf.SegmentCount < 3 || bf.SegmentLen == 0 {
		return true
	}
	hk := mixHash64(term, bf.Seed)
	fval := uint8(hk ^ (hk >> 32))
	if fval == 0 {
		fval = 1
	}
	segCountLen := (bf.SegmentCount - 2) * bf.SegmentLen
	h0, h1, h2 := fuseLocations(hk, bf.SegmentLen, bf.SegmentLenMask, segCountLen)
	if int(h0) >= len(bf.Fingerprints) || int(h1) >= len(bf.Fingerprints) || int(h2) >= len(bf.Fingerprints) {
		return true
	}
	return (bf.Fingerprints[h0] ^ bf.Fingerprints[h1] ^ bf.Fingerprints[h2]) == fval
}

func mixHash64(s string, seed uint64) uint64 {
	h := seed ^ uint64(len(s))*0x9e3779b97f4a7c15
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 0xbf58476d1ce4e5b9
		h ^= h >> 31
	}
	h ^= h >> 30
	h *= 0xbf58476d1ce4e5b9
	h ^= h >> 27
	h *= 0x94d049bb133111eb
	h ^= h >> 31
	return h
}

func fuseLocations(hash uint64, segLen, segMask, segCountLen uint32) (uint32, uint32, uint32) {
	hi, _ := bits.Mul64(hash, uint64(segCountLen))
	h0 := uint32(hi)
	h0Seg := h0 &^ segMask
	h1 := h0Seg + segLen + uint32((hash>>18)&uint64(segMask))
	h2 := h0Seg + 2*segLen + uint32((hash>>36)&uint64(segMask))
	return h0, h1, h2
}

// SearchHit represents a scored document/fact from Tie-Safe Block-Max WAND.
type SearchHit struct {
	DocIndex       int     `json:"doc_index"`
	FactID         string  `json:"fact_id"`
	RevisionDigest string  `json:"revision_digest"`
	LexicalScore   float64 `json:"lexical_score"`
	ResidencyBonus float64 `json:"residency_bonus"`
	CombinedScore  float64 `json:"combined_score"`
}

// MmapIndex reads inverted postings, BinaryFuse8 filter, and doc lengths directly from a zero-copy OS mmap view
// with RWMutex-guarded unmapping so concurrent Close() and SearchBM25F() can NEVER trigger a SIGSEGV.
type MmapIndex struct {
	mu             sync.RWMutex
	closed         bool
	mf             *MappedFile
	buf            []byte
	hasLedgerHash  bool
	ledgerDigest   [16]byte
	numDocs        int
	avgWeightedLen float64
	docLengths     []uint32
	filter         BinaryFuse8
	termCount      int
	termTableOff   int
}

// MatchesLedger returns true when the memory-mapped index matches ledger's exact record count and revision digest chain.
func (idx *MmapIndex) MatchesLedger(ledger *MemoryLedger) bool {
	if idx == nil || ledger == nil {
		return false
	}
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.closed || idx.numDocs != len(ledger.Records) {
		return false
	}
	if idx.hasLedgerHash {
		return idx.ledgerDigest == ledger.ContentDigest()
	}
	return true
}

// BuildIndexFile serializes a zero-copy mmap segment (`SKIDX002`) from a MemoryLedger.
func BuildIndexFile(path string, ledger *MemoryLedger) error {
	numDocs := len(ledger.Records)
	docLens := make([]uint32, numDocs)
	type postEntry struct {
		docID    uint32
		pseudoTF uint32
	}
	postings := make(map[string][]postEntry)
	var totalLen uint64

	addField := func(text string, weight uint32, tfMap map[string]uint32) uint32 {
		toks := TokenizeBilingualCode(text)
		for _, t := range toks {
			tfMap[t] += weight
		}
		return uint32(len(toks)) * weight
	}

	for i, rec := range ledger.Records {
		tfMap := make(map[string]uint32)
		var dLen uint32
		dLen += addField(rec.Entity, 25, tfMap)
		dLen += addField(rec.Attribute, 18, tfMap)
		dLen += addField(rec.Value+" "+rec.Unit, 16, tfMap)
		dLen += addField(rec.Body+" "+rec.FactID, 10, tfMap)
		if dLen == 0 {
			dLen = 10
		}
		docLens[i] = dLen
		totalLen += uint64(dLen)

		terms := make([]string, 0, len(tfMap))
		for t := range tfMap {
			terms = append(terms, t)
		}
		sort.Strings(terms)
		for _, t := range terms {
			postings[t] = append(postings[t], postEntry{docID: uint32(i), pseudoTF: tfMap[t]})
		}
	}

	avgLen := 10.0
	if numDocs > 0 {
		avgLen = float64(totalLen) / float64(numDocs)
	}

	allTerms := make([]string, 0, len(postings))
	for t := range postings {
		allTerms = append(allTerms, t)
	}
	sort.Strings(allTerms)
	bf := BuildBinaryFuse8(allTerms)

	var dataBlob bytes.Buffer
	type termMeta struct {
		term       string
		df         uint32
		postingOff uint32
		postingLen uint32
	}
	metas := make([]termMeta, len(allTerms))

	for idx, term := range allTerms {
		plist := postings[term]
		docIDs := make([]uint32, len(plist))
		tfs := make([]uint32, len(plist))
		for j, pe := range plist {
			docIDs[j] = pe.docID
			tfs[j] = pe.pseudoTF
		}
		ef := EncodeEliasFano(docIDs)
		numBlocks := (len(plist) + bmwBlockSize - 1) / bmwBlockSize

		var pBuf bytes.Buffer
		var hdr [14]byte
		binary.LittleEndian.PutUint32(hdr[0:4], uint32(ef.Count))
		binary.LittleEndian.PutUint32(hdr[4:8], ef.Universe)
		hdr[8] = ef.LowWidth
		hdr[9] = 0
		binary.LittleEndian.PutUint32(hdr[10:14], uint32(len(ef.LowBits)))
		pBuf.Write(hdr[:])
		pBuf.Write(ef.LowBits)
		var hbLen [4]byte
		binary.LittleEndian.PutUint32(hbLen[:], uint32(len(ef.HighBits)))
		pBuf.Write(hbLen[:])
		pBuf.Write(ef.HighBits)

		var blkCnt [4]byte
		binary.LittleEndian.PutUint32(blkCnt[:], uint32(numBlocks))
		pBuf.Write(blkCnt[:])
		for b := 0; b < numBlocks; b++ {
			st := b * bmwBlockSize
			en := st + bmwBlockSize
			if en > len(plist) {
				en = len(plist)
			}
			var maxTF uint32
			minDL := uint32(^uint32(0))
			for j := st; j < en; j++ {
				if tfs[j] > maxTF {
					maxTF = tfs[j]
				}
				dl := docLens[docIDs[j]]
				if dl < minDL {
					minDL = dl
				}
			}
			var bRec [12]byte
			binary.LittleEndian.PutUint32(bRec[0:4], docIDs[en-1])
			binary.LittleEndian.PutUint32(bRec[4:8], maxTF)
			binary.LittleEndian.PutUint32(bRec[8:12], minDL)
			pBuf.Write(bRec[:])
		}

		for _, v := range tfs {
			var tb [4]byte
			binary.LittleEndian.PutUint32(tb[:], v)
			pBuf.Write(tb[:])
		}

		if uint64(dataBlob.Len())+uint64(pBuf.Len()) > math.MaxUint32 {
			return errors.New("store: postings dataBlob exceeds uint32 segment limit")
		}
		off := uint32(dataBlob.Len())
		pBytes := pBuf.Bytes()
		dataBlob.Write(pBytes)
		metas[idx] = termMeta{
			term:       term,
			df:         uint32(len(plist)),
			postingOff: off,
			postingLen: uint32(len(pBytes)),
		}
	}

	var strPool bytes.Buffer
	var dirBuf bytes.Buffer
	for _, m := range metas {
		if uint64(strPool.Len())+uint64(len(m.term)) > math.MaxUint32 {
			return errors.New("store: term string pool exceeds uint32 segment limit")
		}
		sOff := uint32(strPool.Len())
		strPool.WriteString(m.term)
		var entry [20]byte
		binary.LittleEndian.PutUint32(entry[0:4], sOff)
		binary.LittleEndian.PutUint32(entry[4:8], uint32(len(m.term)))
		binary.LittleEndian.PutUint32(entry[8:12], m.df)
		binary.LittleEndian.PutUint32(entry[12:16], m.postingOff)
		binary.LittleEndian.PutUint32(entry[16:20], m.postingLen)
		dirBuf.Write(entry[:])
	}

	var out bytes.Buffer
	out.WriteString(idxMagicV2)
	ld := ledger.ContentDigest()
	out.Write(ld[:])

	var topHdr [20]byte
	binary.LittleEndian.PutUint32(topHdr[0:4], uint32(numDocs))
	binary.LittleEndian.PutUint64(topHdr[4:12], math.Float64bits(avgLen))
	binary.LittleEndian.PutUint32(topHdr[12:16], uint32(len(metas)))
	binary.LittleEndian.PutUint32(topHdr[16:20], uint32(len(bf.Fingerprints)))
	out.Write(topHdr[:])

	for _, dl := range docLens {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], dl)
		out.Write(b[:])
	}

	if len(bf.Fingerprints) > 0 {
		var fHdr [20]byte
		binary.LittleEndian.PutUint64(fHdr[0:8], bf.Seed)
		binary.LittleEndian.PutUint32(fHdr[8:12], bf.SegmentLen)
		binary.LittleEndian.PutUint32(fHdr[12:16], bf.SegmentLenMask)
		binary.LittleEndian.PutUint32(fHdr[16:20], bf.SegmentCount)
		out.Write(fHdr[:])
		out.Write(bf.Fingerprints)
	}

	var secSizes [8]byte
	binary.LittleEndian.PutUint32(secSizes[0:4], uint32(strPool.Len()))
	binary.LittleEndian.PutUint32(secSizes[4:8], uint32(dataBlob.Len()))
	out.Write(secSizes[:])
	out.Write(dirBuf.Bytes())
	out.Write(strPool.Bytes())
	out.Write(dataBlob.Bytes())

	body := out.Bytes()
	var trl [4]byte
	binary.LittleEndian.PutUint32(trl[:], crc32.ChecksumIEEE(body))
	finalBytes := make([]byte, len(body)+4)
	copy(finalBytes, body)
	copy(finalBytes[len(body):], trl[:])

	return AtomicWriteFile(path, finalBytes, 0o644)
}

// OpenMmapIndex opens and validates a zero-copy memory-mapped `SKIDX001`/`SKIDX002` segment with strict bounds checks.
func OpenMmapIndex(path string) (*MmapIndex, error) {
	mf, err := OpenMmap(path)
	if err != nil {
		return nil, err
	}
	raw := mf.Bytes()
	const trailerLen = 4
	if len(raw) < 8+20+8+trailerLen {
		_ = mf.Close()
		return nil, errors.New("store: truncated .skidx mmap file")
	}
	magic := string(raw[:8])
	hasLedgerHash := false
	hdrStart := 8
	switch magic {
	case idxMagicV1:
		hdrStart = 8
	case idxMagicV2:
		hasLedgerHash = true
		hdrStart = 24
	default:
		_ = mf.Close()
		return nil, errors.New("store: invalid .skidx magic header")
	}
	if len(raw) < hdrStart+20+8+trailerLen {
		_ = mf.Close()
		return nil, errors.New("store: truncated .skidx v2 header")
	}

	bodyLimit := len(raw) - trailerLen
	crcGot := crc32.ChecksumIEEE(raw[:bodyLimit])
	crcExp := binary.LittleEndian.Uint32(raw[bodyLimit:])
	if crcGot != crcExp {
		_ = mf.Close()
		return nil, errors.New("store: .skidx CRC32 integrity mismatch")
	}

	var lDigest [16]byte
	if hasLedgerHash {
		copy(lDigest[:], raw[8:24])
	}

	numDocsU64 := uint64(binary.LittleEndian.Uint32(raw[hdrStart : hdrStart+4]))
	avgLen := math.Float64frombits(binary.LittleEndian.Uint64(raw[hdrStart+4 : hdrStart+12]))
	termCountU64 := uint64(binary.LittleEndian.Uint32(raw[hdrStart+12 : hdrStart+16]))
	fpLenU64 := uint64(binary.LittleEndian.Uint32(raw[hdrStart+16 : hdrStart+20]))

	posU64 := uint64(hdrStart + 20)
	if posU64+numDocsU64*4 > uint64(bodyLimit) {
		_ = mf.Close()
		return nil, errors.New("store: corrupt .skidx docLengths section bounds")
	}
	numDocs := int(numDocsU64)
	pos := int(posU64)
	docLens := make([]uint32, numDocs)
	for i := 0; i < numDocs; i++ {
		docLens[i] = binary.LittleEndian.Uint32(raw[pos+i*4 : pos+(i+1)*4])
	}
	pos += numDocs * 4

	var bf BinaryFuse8
	if fpLenU64 > 0 {
		if uint64(pos)+20+fpLenU64 > uint64(bodyLimit) {
			_ = mf.Close()
			return nil, errors.New("store: corrupt .skidx BinaryFuse8 section bounds")
		}
		fpLen := int(fpLenU64)
		bf.Seed = binary.LittleEndian.Uint64(raw[pos : pos+8])
		bf.SegmentLen = binary.LittleEndian.Uint32(raw[pos+8 : pos+12])
		bf.SegmentLenMask = binary.LittleEndian.Uint32(raw[pos+12 : pos+16])
		bf.SegmentCount = binary.LittleEndian.Uint32(raw[pos+16 : pos+20])
		isPow2 := bf.SegmentLen >= 16 && (bf.SegmentLen&(bf.SegmentLen-1)) == 0
		if !isPow2 || bf.SegmentLenMask != bf.SegmentLen-1 || bf.SegmentCount < 3 ||
			uint64(bf.SegmentLen)*uint64(bf.SegmentCount) != uint64(fpLen) {
			_ = mf.Close()
			return nil, errors.New("store: corrupt .skidx BinaryFuse8 power-of-two geometry")
		}
		pos += 20
		bf.Fingerprints = raw[pos : pos+fpLen]
		pos += fpLen
	}

	if uint64(pos)+8 > uint64(bodyLimit) {
		_ = mf.Close()
		return nil, errors.New("store: corrupt .skidx table header bounds")
	}
	strLenU64 := uint64(binary.LittleEndian.Uint32(raw[pos : pos+4]))
	dataLenU64 := uint64(binary.LittleEndian.Uint32(raw[pos+4 : pos+8]))
	if uint64(pos)+8+termCountU64*20+strLenU64+dataLenU64 > uint64(bodyLimit) {
		_ = mf.Close()
		return nil, errors.New("store: corrupt .skidx directory/string/postings section bounds")
	}

	return &MmapIndex{
		mf:             mf,
		buf:            raw[:bodyLimit],
		hasLedgerHash:  hasLedgerHash,
		ledgerDigest:   lDigest,
		numDocs:        numDocs,
		avgWeightedLen: avgLen,
		docLengths:     docLens,
		filter:         bf,
		termCount:      int(termCountU64),
		termTableOff:   pos,
	}, nil
}

// Close waits for in-flight readers, zeroes all mmap-backed slice references, and releases the OS mapping.
func (idx *MmapIndex) Close() error {
	if idx == nil {
		return nil
	}
	idx.mu.Lock()
	defer idx.mu.Unlock()
	if idx.closed {
		return nil
	}
	idx.closed = true
	idx.buf = nil
	idx.filter = BinaryFuse8{}
	if idx.mf == nil {
		return nil
	}
	err := idx.mf.Close()
	idx.mf = nil
	return err
}

type termCursor struct {
	idf        float64
	docIDs     []uint32
	tfs        []uint32
	blockLast  []uint32
	blockUpper []float64
	maxUpper   float64
	pos        int
}

func (c *termCursor) curDoc() uint32 {
	if c.pos >= len(c.docIDs) {
		return ^uint32(0)
	}
	return c.docIDs[c.pos]
}

// advanceTo uses binary search over the remaining sorted posting slice (`O(log N)` gallop/skip).
func (c *termCursor) advanceTo(target uint32) {
	rem := len(c.docIDs) - c.pos
	if rem <= 0 || c.docIDs[c.pos] >= target {
		return
	}
	if rem <= 8 {
		for c.pos < len(c.docIDs) && c.docIDs[c.pos] < target {
			c.pos++
		}
		return
	}
	off := sort.Search(rem, func(i int) bool {
		return c.docIDs[c.pos+i] >= target
	})
	c.pos += off
}

func (c *termCursor) curBlockUpper() (upper float64, blockEnd uint32) {
	bIdx := c.pos / bmwBlockSize
	if bIdx >= len(c.blockUpper) {
		return 0, ^uint32(0)
	}
	return c.blockUpper[bIdx], c.blockLast[bIdx]
}

func (idx *MmapIndex) lookupTermZeroCopyLocked(term string) (df uint32, pSlice []byte, found bool) {
	if !idx.filter.MayContain(term) {
		return 0, nil, false
	}
	base := idx.termTableOff
	if base < 0 || base+8 > len(idx.buf) {
		return 0, nil, false
	}
	strLenU64 := uint64(binary.LittleEndian.Uint32(idx.buf[base : base+4]))
	dataLenU64 := uint64(binary.LittleEndian.Uint32(idx.buf[base+4 : base+8]))
	dirStartU64 := uint64(base + 8)
	strStartU64 := dirStartU64 + uint64(idx.termCount)*20
	postStartU64 := strStartU64 + strLenU64
	if postStartU64+dataLenU64 > uint64(len(idx.buf)) {
		return 0, nil, false
	}
	dirStart := int(dirStartU64)
	strStart := int(strStartU64)
	postStart := int(postStartU64)

	lo, hi := 0, idx.termCount-1
	for lo <= hi {
		mid := int(uint(lo+hi) >> 1)
		eOff := dirStart + mid*20
		sOffU64 := uint64(binary.LittleEndian.Uint32(idx.buf[eOff : eOff+4]))
		sLenU64 := uint64(binary.LittleEndian.Uint32(idx.buf[eOff+4 : eOff+8]))
		if sOffU64+sLenU64 > strLenU64 {
			return 0, nil, false
		}
		cand := string(idx.buf[strStart+int(sOffU64) : strStart+int(sOffU64+sLenU64)])
		if cand == term {
			df = binary.LittleEndian.Uint32(idx.buf[eOff+8 : eOff+12])
			pOffU64 := uint64(binary.LittleEndian.Uint32(idx.buf[eOff+12 : eOff+16]))
			pLenU64 := uint64(binary.LittleEndian.Uint32(idx.buf[eOff+16 : eOff+20]))
			if pOffU64+pLenU64 > dataLenU64 {
				return 0, nil, false
			}
			return df, idx.buf[postStart+int(pOffU64) : postStart+int(pOffU64+pLenU64)], true
		}
		if cand < term {
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	return 0, nil, false
}

// SearchBM25F executes Tie-Safe Block-Max WAND over the zero-copy mmap index with pre-ranking visibility
// and live KV-cache residency bonus (`0` top-k discrepancy vs exhaustive brute-force evaluation).
func (idx *MmapIndex) SearchBM25F(
	query string,
	ledger *MemoryLedger,
	topK int,
	validAt int64,
	knownSeq uint64,
	allowedScopes map[string]bool,
	residencyBonusByDigest map[string]float64,
) []SearchHit {
	if idx == nil || topK <= 0 || ledger == nil {
		return nil
	}
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.closed || idx.numDocs == 0 || len(idx.buf) == 0 {
		return nil
	}

	qTermsRaw := TokenizeBilingualCode(query)
	if len(qTermsRaw) == 0 && utf8.RuneCountInString(query) > 0 {
		qTermsRaw = []string{strings.ToLower(strings.TrimSpace(query))}
	}
	qFreq := make(map[string]int)
	var uniqTerms []string
	for _, qt := range qTermsRaw {
		if qFreq[qt] == 0 {
			uniqTerms = append(uniqTerms, qt)
		}
		qFreq[qt]++
	}

	visible := make([]bool, idx.numDocs)
	docBonus := make([]float64, idx.numDocs)
	visCount := 0
	var visLenSum float64
	maxResBonus := 0.0
	for i := 0; i < idx.numDocs && i < len(ledger.Records); i++ {
		if ledger.Records[i].VisibleAt(validAt, knownSeq, allowedScopes) {
			visible[i] = true
			visCount++
			visLenSum += float64(idx.docLengths[i])
			if residencyBonusByDigest != nil {
				if b := residencyBonusByDigest[ledger.Records[i].RevisionDigest]; b > 0 {
					docBonus[i] = b
					if b > maxResBonus {
						maxResBonus = b
					}
				}
			}
		}
	}
	if visCount == 0 {
		return nil
	}
	avgDL := visLenSum / float64(visCount)
	if avgDL <= 0 {
		avgDL = idx.avgWeightedLen
	}

	const k1 = 1.2
	const bParam = 0.75
	const deltaBM25Plus = 0.5

	bm25TermScore := func(idf, tf, dl float64) float64 {
		if tf <= 0 {
			return 0
		}
		normTF := (tf * (k1 + 1.0)) / (tf + k1*(1.0-bParam+bParam*(dl/avgDL)))
		return idf * (normTF + deltaBM25Plus)
	}

	var cursors []*termCursor
	for _, qt := range uniqTerms {
		_, pBytes, ok := idx.lookupTermZeroCopyLocked(qt)
		if !ok || len(pBytes) < 18 {
			continue
		}
		cntU64 := uint64(binary.LittleEndian.Uint32(pBytes[0:4]))
		univ := binary.LittleEndian.Uint32(pBytes[4:8])
		lw := pBytes[8]
		lbLenU64 := uint64(binary.LittleEndian.Uint32(pBytes[10:14]))
		if lw > 32 || 14+lbLenU64+4 > uint64(len(pBytes)) || cntU64 > uint64(idx.numDocs) {
			continue
		}
		cnt := int(cntU64)
		p := 14
		lowSlice := pBytes[p : p+int(lbLenU64)]
		p += int(lbLenU64)
		hbLenU64 := uint64(binary.LittleEndian.Uint32(pBytes[p : p+4]))
		p += 4
		if uint64(p)+hbLenU64+4 > uint64(len(pBytes)) {
			continue
		}
		highSlice := pBytes[p : p+int(hbLenU64)]
		p += int(hbLenU64)

		if int(lw)*cnt > len(lowSlice)*8 {
			continue
		}
		docIDs := DecodeEliasFano(EliasFanoList{
			Count:    cnt,
			Universe: univ,
			LowWidth: lw,
			LowBits:  lowSlice,
			HighBits: highSlice,
		})
		if len(docIDs) != cnt {
			continue
		}

		blkCountU64 := uint64(binary.LittleEndian.Uint32(pBytes[p : p+4]))
		p += 4
		if uint64(p)+blkCountU64*12+cntU64*4 > uint64(len(pBytes)) {
			continue
		}
		blkCount := int(blkCountU64)
		bLast := make([]uint32, blkCount)
		bMaxTF := make([]uint32, blkCount)
		bMinDL := make([]uint32, blkCount)
		for bi := 0; bi < blkCount; bi++ {
			bLast[bi] = binary.LittleEndian.Uint32(pBytes[p : p+4])
			bMaxTF[bi] = binary.LittleEndian.Uint32(pBytes[p+4 : p+8])
			bMinDL[bi] = binary.LittleEndian.Uint32(pBytes[p+8 : p+12])
			p += 12
		}
		tfs := make([]uint32, cnt)
		visDF := 0
		corruptDocID := false
		for j := 0; j < cnt; j++ {
			if int(docIDs[j]) >= idx.numDocs {
				corruptDocID = true
				break
			}
			tfs[j] = binary.LittleEndian.Uint32(pBytes[p+j*4 : p+(j+1)*4])
			if visible[docIDs[j]] {
				visDF++
			}
		}
		if corruptDocID || visDF == 0 {
			continue
		}
		qfBoost := 1.0 + math.Log(float64(qFreq[qt]))
		idf := math.Log(1.0+(float64(visCount)-float64(visDF)+0.5)/(float64(visDF)+0.5)) * qfBoost

		bUpper := make([]float64, blkCount)
		maxU := 0.0
		for bi := 0; bi < blkCount; bi++ {
			u := bm25TermScore(idf, float64(bMaxTF[bi]), float64(bMinDL[bi]))
			bUpper[bi] = u
			if u > maxU {
				maxU = u
			}
		}
		cursors = append(cursors, &termCursor{
			idf:        idf,
			docIDs:     docIDs,
			tfs:        tfs,
			blockLast:  bLast,
			blockUpper: bUpper,
			maxUpper:   maxU,
		})
	}
	if len(cursors) == 0 {
		return nil
	}

	var heap []SearchHit
	threshold := 0.0

	insertHit := func(h SearchHit) {
		heap = append(heap, h)
		sort.Slice(heap, func(i, j int) bool {
			if math.Abs(heap[i].CombinedScore-heap[j].CombinedScore) > 1e-12 {
				return heap[i].CombinedScore > heap[j].CombinedScore
			}
			return heap[i].RevisionDigest < heap[j].RevisionDigest
		})
		if len(heap) > topK {
			heap = heap[:topK]
		}
		if len(heap) == topK {
			threshold = heap[topK-1].CombinedScore
		}
	}

	for {
		sort.Slice(cursors, func(i, j int) bool {
			return cursors[i].curDoc() < cursors[j].curDoc()
		})
		if cursors[0].curDoc() == ^uint32(0) {
			break
		}

		margin := 1e-11 * math.Max(1.0, threshold)
		cumUpper := maxResBonus
		pivotIdx := -1
		for i, c := range cursors {
			if c.curDoc() == ^uint32(0) {
				break
			}
			cumUpper += c.maxUpper
			if len(heap) < topK || cumUpper+margin >= threshold {
				pivotIdx = i
				break
			}
		}
		if pivotIdx == -1 {
			break
		}
		pivotDoc := cursors[pivotIdx].curDoc()
		if pivotDoc == ^uint32(0) {
			break
		}

		if cursors[0].curDoc() == pivotDoc {
			// Tight Block-Max check across ALL cursors up to pivotIdx (enabling safe jump past minBlockEnd!).
			blkSum := maxResBonus
			minBlockEnd := ^uint32(0)
			for i := 0; i <= pivotIdx && i < len(cursors); i++ {
				bu, be := cursors[i].curBlockUpper()
				blkSum += bu
				if be < minBlockEnd {
					minBlockEnd = be
				}
			}
			if pivotIdx+1 < len(cursors) && cursors[pivotIdx+1].curDoc() <= minBlockEnd {
				if cursors[pivotIdx+1].curDoc() > 0 && cursors[pivotIdx+1].curDoc()-1 < minBlockEnd {
					minBlockEnd = cursors[pivotIdx+1].curDoc() - 1
				}
			}
			if len(heap) == topK && blkSum+margin < threshold {
				nextTarget := pivotDoc + 1
				if minBlockEnd != ^uint32(0) && minBlockEnd+1 > nextTarget {
					nextTarget = minBlockEnd + 1
				}
				for i := 0; i <= pivotIdx && i < len(cursors); i++ {
					if cursors[i].curDoc() < nextTarget {
						cursors[i].advanceTo(nextTarget)
					}
				}
				continue
			}

			if int(pivotDoc) < len(visible) && visible[pivotDoc] {
				lex := 0.0
				dl := float64(idx.docLengths[pivotDoc])
				for i := 0; i < len(cursors) && cursors[i].curDoc() == pivotDoc; i++ {
					tf := float64(cursors[i].tfs[cursors[i].pos])
					lex += bm25TermScore(cursors[i].idf, tf, dl)
				}
				rec := ledger.Records[pivotDoc]
				bonus := docBonus[pivotDoc]
				comb := lex + bonus
				if len(heap) < topK || comb+margin >= threshold {
					insertHit(SearchHit{
						DocIndex:       int(pivotDoc),
						FactID:         rec.FactID,
						RevisionDigest: rec.RevisionDigest,
						LexicalScore:   lex,
						ResidencyBonus: bonus,
						CombinedScore:  comb,
					})
				}
			}
			for i := 0; i < len(cursors) && cursors[i].curDoc() == pivotDoc; i++ {
				cursors[i].pos++
			}
		} else {
			for i := 0; i < pivotIdx; i++ {
				cursors[i].advanceTo(pivotDoc)
			}
		}
	}
	return heap
}
