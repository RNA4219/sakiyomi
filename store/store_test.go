package store

import (
	"encoding/binary"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestEliasFanoRoundtripAndMaxUint32NoOverflow(t *testing.T) {
	in := []uint32{0, 3, 7, 19, 128, 129, 512, 4099, 65535}
	ef := EncodeEliasFano(in)
	got := DecodeEliasFano(ef)
	if !reflect.DeepEqual(in, got) {
		t.Fatalf("elias-fano mismatch: want %v, got %v", in, got)
	}
	// Red-team boundary: MaxUint32 element must not wrap u+1 to 0!
	efMax := EncodeEliasFano([]uint32{1, math.MaxUint32})
	gotMax := DecodeEliasFano(efMax)
	if len(gotMax) != 2 || gotMax[0] != 1 || gotMax[1] != math.MaxUint32 {
		t.Fatalf("elias-fano MaxUint32 failed: %v", gotMax)
	}
}

func TestCraftedValidCRC32CorruptHeaderNoPanic(t *testing.T) {
	dir := t.TempDir()
	badPath := filepath.Join(dir, "crafted.skidx")
	body := make([]byte, 36)
	copy(body[:8], []byte(idxMagic))
	binary.LittleEndian.PutUint32(body[8:12], 0xFFFFFFFF) // numDocs = 4,294,967,295 -> overflow attempt
	var trl [4]byte
	binary.LittleEndian.PutUint32(trl[:], crc32.ChecksumIEEE(body))
	if err := os.WriteFile(badPath, append(body, trl[:]...), 0o644); err != nil {
		t.Fatal(err)
	}
	if idx, err := OpenMmapIndex(badPath); err == nil {
		_ = idx.Close()
		t.Fatal("expected crafted valid-CRC32 overflow .skidx to be rejected safely without panic")
	}
}

func TestMmapIndexAndBiTemporalClosure(t *testing.T) {
	dir := t.TempDir()
	idxPath := filepath.Join(dir, "seg.skidx")
	l := &MemoryLedger{}
	l.Ingest(FactRecord{
		FactID:    "k1",
		Entity:    "CacheRouter",
		Attribute: "maxSlotCount",
		Value:     "4",
		Scope:     "public",
		ValidFrom: 10,
	})
	l.Ingest(FactRecord{
		FactID:      "k1-exc",
		Entity:      "CacheRouter",
		Attribute:   "dgxOverride",
		Value:       "1",
		Scope:       "public",
		ValidFrom:   10,
		ExceptionOf: "k1",
	})
	if err := BuildIndexFile(idxPath, l); err != nil {
		t.Fatal(err)
	}
	idx, err := OpenMmapIndex(idxPath)
	if err != nil {
		t.Fatal(err)
	}
	hits := idx.SearchBM25F("CacheRouter maxSlotCount", l, 5, 20, 0, map[string]bool{"public": true}, nil)
	if len(hits) == 0 {
		t.Fatal("expected BM25F hit on camelCase identifier")
	}
	cl := l.ExpandClosureAndAssociative([]int{hits[0].DocIndex}, nil, 20, 0, map[string]bool{"public": true}, 1)
	if len(cl.Selected) != 2 {
		t.Fatalf("expected mandatory exception closure of size 2, got %d", len(cl.Selected))
	}
	if err := idx.Close(); err != nil {
		t.Fatal(err)
	}
}
