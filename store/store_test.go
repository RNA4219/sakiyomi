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
	copy(body[:8], []byte(idxMagicV1))
	binary.LittleEndian.PutUint32(body[8:12], 0xFFFFFFFF)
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

func TestMmapIndexGenerationalFallbackAndBiTemporalClosure(t *testing.T) {
	dir := t.TempDir()
	l := &MemoryLedger{}
	l.Ingest(FactRecord{
		FactID:    "k1",
		Entity:    "CacheRouter",
		Attribute: "maxSlotCount_v1",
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
	idxPath, err := WriteGenerationalIndex(dir, l)
	if err != nil {
		t.Fatal(err)
	}
	idx, err := OpenMmapIndex(idxPath)
	if err != nil {
		t.Fatal(err)
	}
	// While idx holds index.skidx open via mmap, ingest a new record and call WriteGenerationalIndex!
	// On Windows this exercises the automatic generational fallback without ERROR_USER_MAPPED_FILE!
	l.Ingest(FactRecord{
		FactID:    "k2",
		Entity:    "CacheRouter",
		Attribute: "quantMode_q8",
		Value:     "q8_0",
		Scope:     "public",
		ValidFrom: 20,
	})
	idxPath2, err := WriteGenerationalIndex(dir, l)
	if err != nil {
		_ = idx.Close()
		t.Fatalf("WriteGenerationalIndex failed while previous mmap was open: %v", err)
	}
	idx2, err := OpenMmapIndex(idxPath2)
	if err != nil {
		_ = idx.Close()
		t.Fatal(err)
	}
	hits := idx2.SearchBM25F("CacheRouter v1 q8", l, 5, 25, 0, map[string]bool{"public": true}, nil)
	if len(hits) == 0 {
		t.Fatal("expected BM25F hit on 1-char SKU suffixes v1 and q8")
	}
	cl := l.ExpandClosureAndAssociative([]int{0}, nil, 25, 0, map[string]bool{"public": true}, 1)
	if len(cl.Selected) < 2 {
		t.Fatalf("expected mandatory exception closure >= 2, got %d", len(cl.Selected))
	}
	if err := idx.Close(); err != nil {
		t.Fatal(err)
	}
	if err := idx2.Close(); err != nil {
		t.Fatal(err)
	}
}
