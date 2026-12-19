package kvtier

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"
)

const (
	kvFileMagic   = "SKKV0001"
	kvFileVersion = uint16(1)
)

// LifecycleState enforces strict visibility fences across all KV tiers and GPU slots.
type LifecycleState string

const (
	StateAbsent      LifecycleState = "ABSENT"
	StateStaging     LifecycleState = "STAGING"
	StateReady       LifecycleState = "READY"
	StateQuarantined LifecycleState = "QUARANTINED"
)

// ExecutionSalt binds physical KV identity to exact model, template, quantization, RoPE, and security scope.
type ExecutionSalt struct {
	ModelID            string `json:"model_id"`
	ChatTemplateDigest string `json:"chat_template_digest"`
	KVQuantization     string `json:"kv_quantization"`
	RoPEPolicy         string `json:"rope_policy"`
	Scope              string `json:"scope"`
}

// Digest computes a domain-separated 32-byte SHA-256 salt digest.
func (s ExecutionSalt) Digest() [32]byte {
	h := sha256.New()
	h.Write([]byte("sakiyomi:exec-salt:v1\x00"))
	writeLenPrefixed(h, s.ModelID)
	writeLenPrefixed(h, s.ChatTemplateDigest)
	writeLenPrefixed(h, s.KVQuantization)
	writeLenPrefixed(h, s.RoPEPolicy)
	writeLenPrefixed(h, s.Scope)
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

func writeLenPrefixed(h interface{ Write([]byte) (int, error) }, v string) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], uint32(len(v)))
	_, _ = h.Write(b[:])
	_, _ = h.Write([]byte(v))
}

// ComputeChainedBlockHashes computes APC-style chained causal block hashes for complete blocks of size blockSize.
func ComputeChainedBlockHashes(salt ExecutionSalt, tokens []int32, blockSize int) []string {
	if blockSize <= 0 {
		blockSize = 16
	}
	numBlocks := len(tokens) / blockSize
	if numBlocks == 0 {
		return nil
	}
	saltDigest := salt.Digest()
	var parent [32]byte
	out := make([]string, numBlocks)
	buf := make([]byte, 4*blockSize)
	for b := 0; b < numBlocks; b++ {
		h := sha256.New()
		h.Write([]byte("sakiyomi:kvblock:v1\x00"))
		h.Write(saltDigest[:])
		h.Write(parent[:])
		slice := tokens[b*blockSize : (b+1)*blockSize]
		for i, tok := range slice {
			binary.LittleEndian.PutUint32(buf[i*4:(i+1)*4], uint32(tok))
		}
		h.Write(buf)
		copy(parent[:], h.Sum(nil))
		out[b] = hex.EncodeToString(parent[:16])
	}
	return out
}

// SlotLease models a physical GPU VRAM slot with monotonic epoch isolation against TOCTOU late callbacks.
type SlotLease struct {
	SlotID            int            `json:"slot_id"`
	State             LifecycleState `json:"state"`
	Epoch             uint64         `json:"epoch"`
	SaltHash          string         `json:"salt_hash"`
	Tokens            []int32        `json:"tokens,omitempty"`
	AnchoredPrefixLen int            `json:"anchored_prefix_len,omitempty"`
	prevTokens        []int32
	prevAnchoredLen   int
	prevSaltHash      string
	BlockHashes       []string `json:"block_hashes,omitempty"`
	FactDigests       []string `json:"fact_digests,omitempty"`
	SnapshotFile      string   `json:"snapshot_file,omitempty"`
	PendingErase      bool     `json:"pending_erase,omitempty"`
	QuarantineReason  string   `json:"quarantine_reason,omitempty"`
	UpdatedAtUnixMs   int64    `json:"updated_at_unix_ms"`
}

// TierRecord stores a verified KV block or whole-slot checkpoint manifest in L1 DRAM or L2 NVMe.
type TierRecord struct {
	BlockHash       string         `json:"block_hash"`
	ParentHash      string         `json:"parent_hash,omitempty"`
	SaltHash        string         `json:"salt_hash"`
	Tier            Tier           `json:"tier"`
	State           LifecycleState `json:"state"`
	Epoch           uint64         `json:"epoch"`
	Tokens          []int32        `json:"tokens"`
	FactDigests     []string       `json:"fact_digests,omitempty"`
	SnapshotFile    string         `json:"snapshot_file,omitempty"`
	PayloadBytes    []byte         `json:"-"`
	DiskPath        string         `json:"disk_path,omitempty"`
	SizeBytes       int64          `json:"size_bytes"`
	PayloadSHA256   string         `json:"payload_sha256"`
	SavingJoules    float64        `json:"saving_joules"`
	UpdatedAtUnixMs int64          `json:"updated_at_unix_ms"`
}

// ResidencyMatch summarizes exact contiguous causal prefix availability across L0, L1, and L2.
type ResidencyMatch struct {
	TotalTokens      int      `json:"total_tokens"`
	BlockSize        int      `json:"block_size"`
	BestL0SlotID     int      `json:"best_l0_slot_id"`
	BestL0SlotEpoch  uint64   `json:"best_l0_slot_epoch"`
	L0ReusableTokens int      `json:"l0_reusable_tokens"`
	L1ReusableTokens int      `json:"l1_reusable_tokens"`
	L2ReusableTokens int      `json:"l2_reusable_tokens"`
	L1SnapshotFile   string   `json:"l1_snapshot_file,omitempty"`
	L2SnapshotFile   string   `json:"l2_snapshot_file,omitempty"`
	IdleSlotID       int      `json:"idle_slot_id"`
	EmptySlotID      int      `json:"empty_slot_id"`
	LRUEvictSlotID   int      `json:"lru_evict_slot_id"`
	MatchedBlocksL1  []string `json:"matched_blocks_l1,omitempty"`
	MatchedBlocksL2  []string `json:"matched_blocks_l2,omitempty"`
}

// Manager coordinates L0 VRAM slot leases, L1 DRAM arena, L2 NVMe CAS KV storage, and fact->tier residency maps.
type Manager struct {
	mu           sync.RWMutex
	blockSize    int
	slots        []*SlotLease
	l1Policy     *S3FIFOTreePolicy
	l2Policy     *S3FIFOTreePolicy
	l1Records    map[string]*TierRecord
	l2Records    map[string]*TierRecord
	l2Dir        string
	tierEpochSeq uint64
}

// ManagerConfig configures the 3-tier KV residency manager.
type ManagerConfig struct {
	NumVRAMSlots int
	BlockSize    int
	L1MaxBytes   int64
	L2MaxBytes   int64
	L2Dir        string
}

// NewManager initializes an epoch-isolated 3-tier KV residency manager.
func NewManager(cfg ManagerConfig) (*Manager, error) {
	if cfg.NumVRAMSlots <= 0 {
		cfg.NumVRAMSlots = 4
	}
	if cfg.BlockSize <= 0 {
		cfg.BlockSize = 16
	}
	if cfg.L1MaxBytes <= 0 {
		cfg.L1MaxBytes = 256 * 1024 * 1024
	}
	if cfg.L2MaxBytes <= 0 {
		cfg.L2MaxBytes = 2 * 1024 * 1024 * 1024
	}
	if cfg.L2Dir != "" {
		if err := os.MkdirAll(cfg.L2Dir, 0o755); err != nil {
			return nil, fmt.Errorf("kvtier: mkdir l2_dir: %w", err)
		}
	}
	slots := make([]*SlotLease, cfg.NumVRAMSlots)
	for i := 0; i < cfg.NumVRAMSlots; i++ {
		slots[i] = &SlotLease{
			SlotID: i,
			State:  StateAbsent,
			Epoch:  0,
		}
	}
	return &Manager{
		blockSize: cfg.BlockSize,
		slots:     slots,
		l1Policy:  NewS3FIFOTreePolicy(cfg.L1MaxBytes, 2048),
		l2Policy:  NewS3FIFOTreePolicy(cfg.L2MaxBytes, 8192),
		l1Records: make(map[string]*TierRecord),
		l2Records: make(map[string]*TierRecord),
		l2Dir:     cfg.L2Dir,
	}, nil
}

// RestorePersistedSlot reconstructs a persisted slot state (preserving monotonic Epoch and QUARANTINED status).
func (m *Manager) RestorePersistedSlot(lease SlotLease, salt ExecutionSalt) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if lease.SlotID < 0 || lease.SlotID >= len(m.slots) {
		return
	}
	sl := m.slots[lease.SlotID]
	sl.Epoch = lease.Epoch
	sl.State = lease.State
	sl.SaltHash = lease.SaltHash
	sl.SnapshotFile = lease.SnapshotFile
	sl.PendingErase = lease.PendingErase
	sl.QuarantineReason = lease.QuarantineReason
	sl.FactDigests = append([]string(nil), lease.FactDigests...)
	if lease.State == StateReady && len(lease.Tokens) > 0 {
		sl.Tokens = append([]int32(nil), lease.Tokens...)
		sl.AnchoredPrefixLen = lease.AnchoredPrefixLen
		sl.BlockHashes = ComputeChainedBlockHashes(salt, sl.Tokens, m.blockSize)
	} else {
		sl.Tokens = nil
		sl.AnchoredPrefixLen = 0
		sl.BlockHashes = nil
		if sl.State == StateStaging {
			sl.State = StateAbsent
		}
	}
	sl.UpdatedAtUnixMs = time.Now().UnixMilli()
}

// ExportSlotLeases returns a deep copy of all SlotLease states (including Tokens and QUARANTINED states) for persistence.
func (m *Manager) ExportSlotLeases() []SlotLease {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]SlotLease, len(m.slots))
	for i, s := range m.slots {
		cp := *s
		cp.Tokens = append([]int32(nil), s.Tokens...)
		cp.BlockHashes = append([]string(nil), s.BlockHashes...)
		cp.FactDigests = append([]string(nil), s.FactDigests...)
		out[i] = cp
	}
	return out
}

// ReconcileWithLiveSlots invalidates local slot metadata if a live inference server slot was externally wiped or shrunk.
func (m *Manager) ReconcileWithLiveSlots(live []int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for i, cachedToks := range live {
		if i < 0 || i >= len(m.slots) {
			continue
		}
		sl := m.slots[i]
		if sl.State != StateReady {
			continue
		}
		if cachedToks == 0 && len(sl.Tokens) > 0 {
			sl.Epoch++
			sl.State = StateAbsent
			sl.Tokens = nil
			sl.BlockHashes = nil
			sl.FactDigests = nil
			sl.UpdatedAtUnixMs = time.Now().UnixMilli()
		} else if cachedToks > 0 && cachedToks < len(sl.Tokens) {
			sl.Epoch++
			sl.Tokens = sl.Tokens[:cachedToks]
			numBlk := cachedToks / m.blockSize
			if numBlk < len(sl.BlockHashes) {
				sl.BlockHashes = sl.BlockHashes[:numBlk]
			}
			sl.UpdatedAtUnixMs = time.Now().UnixMilli()
		}
	}
}

// BeginSlotStaging increments the slot's monotonic epoch and moves it to STAGING.
func (m *Manager) BeginSlotStaging(slotID int) (uint64, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID < 0 || slotID >= len(m.slots) {
		return 0, fmt.Errorf("kvtier: invalid slot_id %d", slotID)
	}
	sl := m.slots[slotID]
	if sl.State == StateQuarantined || sl.PendingErase {
		return 0, fmt.Errorf("kvtier: slot %d is QUARANTINED (%s); physical erase required before reuse", slotID, sl.QuarantineReason)
	}
	sl.Epoch++
	sl.prevTokens = sl.Tokens
	sl.prevAnchoredLen = sl.AnchoredPrefixLen
	sl.prevSaltHash = sl.SaltHash
	sl.State = StateStaging
	sl.Tokens = nil
	sl.AnchoredPrefixLen = 0
	sl.BlockHashes = nil
	sl.FactDigests = nil
	sl.UpdatedAtUnixMs = time.Now().UnixMilli()
	return sl.Epoch, nil
}

// ClaimIdleStagingSlot atomically selects an idle/evictable slot and transitions it to STAGING in a single lock acquisition
// (eliminating TOCTOU double-prewarm races between concurrent speculative goroutines).
func (m *Manager) ClaimIdleStagingSlot(excludeSlotID int) (slotID int, epoch uint64, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	target := -1
	for _, sl := range m.slots {
		if sl.State == StateAbsent && !sl.PendingErase && sl.SlotID != excludeSlotID {
			target = sl.SlotID
			break
		}
	}
	if target < 0 {
		minTok := int(^uint(0) >> 1)
		for _, sl := range m.slots {
			if sl.State == StateReady && !sl.PendingErase && sl.SlotID != excludeSlotID && len(sl.Tokens) < minTok {
				minTok = len(sl.Tokens)
				target = sl.SlotID
			}
		}
	}
	if target < 0 {
		return -1, 0, errors.New("kvtier: no available non-quarantined staging slot")
	}
	sl := m.slots[target]
	sl.Epoch++
	sl.prevTokens = sl.Tokens
	sl.prevAnchoredLen = sl.AnchoredPrefixLen
	sl.prevSaltHash = sl.SaltHash
	sl.State = StateStaging
	sl.Tokens = nil
	sl.AnchoredPrefixLen = 0
	sl.BlockHashes = nil
	sl.FactDigests = nil
	sl.UpdatedAtUnixMs = time.Now().UnixMilli()
	return target, sl.Epoch, nil
}

// AbortSlotStaging rolls back a cancelled/timed-out STAGING attempt cleanly without permanently quarantining healthy slots
// when the operation failed before mutating device tensors (e.g., HTTP 501 or pre-dispatch timeout).
func (m *Manager) AbortSlotStaging(slotID int, epoch uint64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID < 0 || slotID >= len(m.slots) {
		return
	}
	sl := m.slots[slotID]
	if sl.Epoch == epoch && sl.State == StateStaging {
		sl.Epoch++
		sl.State = StateAbsent
		sl.Tokens = nil
		sl.BlockHashes = nil
		sl.FactDigests = nil
		sl.UpdatedAtUnixMs = time.Now().UnixMilli()
	}
}

// CommitSlotReady publishes a verified token prefix on slotID ONLY if epoch matches the active staging epoch.
func (m *Manager) CommitSlotReady(slotID int, epoch uint64, salt ExecutionSalt, tokens []int32, snapshotFile string, factDigests ...[]string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID < 0 || slotID >= len(m.slots) {
		return fmt.Errorf("kvtier: invalid slot_id %d", slotID)
	}
	sl := m.slots[slotID]
	if sl.State == StateQuarantined || sl.PendingErase {
		return fmt.Errorf("kvtier: slot %d is QUARANTINED; late commit rejected", slotID)
	}
	if sl.Epoch != epoch || sl.State != StateStaging {
		return fmt.Errorf("kvtier: stale or mismatched slot epoch (got %d in state %s, current %d)", epoch, sl.State, sl.Epoch)
	}
	saltDigest := salt.Digest()
	newSaltHex := hex.EncodeToString(saltDigest[:16])
	tokCopy := make([]int32, len(tokens))
	copy(tokCopy, tokens)
	preservedAnchor := 0
	if sl.prevAnchoredLen > 0 && sl.prevSaltHash == newSaltHex && commonPrefixLen(sl.prevTokens, tokCopy) >= sl.prevAnchoredLen-4 {
		preservedAnchor = sl.prevAnchoredLen
		if preservedAnchor > len(tokCopy) {
			preservedAnchor = len(tokCopy)
		}
	}
	sl.prevTokens = nil
	sl.prevAnchoredLen = 0
	sl.prevSaltHash = ""
	sl.State = StateReady
	sl.SaltHash = newSaltHex
	sl.Tokens = tokCopy
	sl.AnchoredPrefixLen = preservedAnchor
	sl.BlockHashes = ComputeChainedBlockHashes(salt, tokCopy, m.blockSize)
	sl.SnapshotFile = snapshotFile
	if len(factDigests) > 0 {
		sl.FactDigests = append([]string(nil), factDigests[0]...)
	}
	sl.QuarantineReason = ""
	sl.UpdatedAtUnixMs = time.Now().UnixMilli()
	return nil
}

// QuarantineSlot isolates a slot after an aborted/failed restore or I/O error so uncertain state is never decoded.
func (m *Manager) QuarantineSlot(slotID int, reason string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID < 0 || slotID >= len(m.slots) {
		return fmt.Errorf("kvtier: invalid slot_id %d", slotID)
	}
	sl := m.slots[slotID]
	sl.Epoch++
	sl.State = StateQuarantined
	sl.PendingErase = true
	sl.Tokens = nil
	sl.BlockHashes = nil
	sl.FactDigests = nil
	sl.QuarantineReason = reason
	sl.UpdatedAtUnixMs = time.Now().UnixMilli()
	return nil
}

// ResetSlotAfterErase clears a quarantined or active slot back to ABSENT AFTER physical `EraseSlotKV` succeeds.
func (m *Manager) ResetSlotAfterErase(slotID int) (uint64, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID < 0 || slotID >= len(m.slots) {
		return 0, fmt.Errorf("kvtier: invalid slot_id %d", slotID)
	}
	sl := m.slots[slotID]
	sl.Epoch++
	sl.State = StateAbsent
	sl.PendingErase = false
	sl.SaltHash = ""
	sl.Tokens = nil
	sl.AnchoredPrefixLen = 0
	sl.BlockHashes = nil
	sl.FactDigests = nil
	sl.SnapshotFile = ""
	sl.QuarantineReason = ""
	sl.UpdatedAtUnixMs = time.Now().UnixMilli()
	return sl.Epoch, nil
}

// ResidencyBonusMap builds a real-time `RevisionDigest -> BM25F residency bonus` lookup table for Stage-1 retrieval
// (`L0_VRAM: +0.35`, `L1_DRAM: +0.20`, `L2_NVME: +0.10`) scoped strictly to matching `salt`.
func (m *Manager) ResidencyBonusMap(salt ExecutionSalt) map[string]float64 {
	m.mu.RLock()
	defer m.mu.RUnlock()

	saltDigest := salt.Digest()
	saltHex := hex.EncodeToString(saltDigest[:16])
	bonuses := make(map[string]float64)

	for _, r2 := range m.l2Records {
		if r2.State == StateReady && r2.SaltHash == saltHex {
			for _, fd := range r2.FactDigests {
				if fd != "" && bonuses[fd] < 0.10 {
					bonuses[fd] = 0.10
				}
			}
		}
	}
	for _, r1 := range m.l1Records {
		if r1.State == StateReady && r1.SaltHash == saltHex {
			for _, fd := range r1.FactDigests {
				if fd != "" && bonuses[fd] < 0.20 {
					bonuses[fd] = 0.20
				}
			}
		}
	}
	for _, sl := range m.slots {
		if sl.State == StateReady && sl.SaltHash == saltHex {
			for _, fd := range sl.FactDigests {
				if fd != "" && bonuses[fd] < 0.35 {
					bonuses[fd] = 0.35
				}
			}
		}
	}
	if len(bonuses) == 0 {
		return nil
	}
	return bonuses
}

// PutL1Block stages and publishes a verified KV block/checkpoint into L1 DRAM with S3-FIFO eviction.
func (m *Manager) PutL1Block(salt ExecutionSalt, blockHash, parentHash string, tokens []int32, payload []byte, savingJoules float64, meta ...string) ([]string, error) {
	if blockHash == "" {
		return nil, errors.New("kvtier: empty block_hash")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	m.tierEpochSeq++
	saltDigest := salt.Digest()
	saltHex := hex.EncodeToString(saltDigest[:16])
	sum := sha256.Sum256(payload)
	payCopy := make([]byte, len(payload))
	copy(payCopy, payload)
	tokCopy := make([]int32, len(tokens))
	copy(tokCopy, tokens)

	snapFile := ""
	var factDigests []string
	if len(meta) > 0 {
		snapFile = meta[0]
		if len(meta) > 1 {
			factDigests = append([]string(nil), meta[1:]...)
		}
	}

	size := int64(len(payCopy))
	if size <= 0 {
		size = int64(len(tokCopy) * 4)
	}
	rec := &TierRecord{
		BlockHash:       blockHash,
		ParentHash:      parentHash,
		SaltHash:        saltHex,
		Tier:            TierL1DRAM,
		State:           StateReady,
		Epoch:           m.tierEpochSeq,
		Tokens:          tokCopy,
		FactDigests:     factDigests,
		SnapshotFile:    snapFile,
		PayloadBytes:    payCopy,
		SizeBytes:       size,
		PayloadSHA256:   hex.EncodeToString(sum[:]),
		SavingJoules:    savingJoules,
		UpdatedAtUnixMs: time.Now().UnixMilli(),
	}
	m.l1Records[blockHash] = rec
	l0Pinned := m.activeL0BlockSetLocked()
	evicted := m.l1Policy.Admit(S3Entry{
		Key:                blockHash,
		ParentKey:          parentHash,
		Tier:               TierL1DRAM,
		SizeBytes:          size,
		DirectSavingJoules: savingJoules,
	}, l0Pinned)
	for _, ev := range evicted {
		delete(m.l1Records, ev)
	}
	return evicted, nil
}

func validateSafeKey(key string) error {
	if key == "" {
		return errors.New("kvtier: empty block_hash")
	}
	for i := 0; i < len(key); i++ {
		c := key[i]
		ok := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-'
		if !ok {
			return fmt.Errorf("kvtier: unsafe character in block_hash %q", key)
		}
	}
	return nil
}

// PutL2NVMeBlock atomically writes a fsynced, checksummed (.skkv) KV block/snapshot manifest to L2 NVMe
// performing disk I/O OUTSIDE the global manager lock so concurrent readers never stall on NVMe writes.
func (m *Manager) PutL2NVMeBlock(salt ExecutionSalt, blockHash, parentHash string, tokens []int32, payload []byte, savingJoules float64, meta ...string) ([]string, error) {
	if err := validateSafeKey(blockHash); err != nil {
		return nil, err
	}
	if m.l2Dir == "" {
		return nil, errors.New("kvtier: l2_dir not configured")
	}

	saltDigest := salt.Digest()
	saltHex := hex.EncodeToString(saltDigest[:16])
	frame, shaHex, err := encodeKVFrame(saltDigest, tokens, payload)
	if err != nil {
		return nil, err
	}

	// Perform temp-file write + fsync OUTSIDE m.mu!
	tmpFile, err := os.CreateTemp(m.l2Dir, ".staging-*.skkv.tmp")
	if err != nil {
		return nil, fmt.Errorf("kvtier: create staging l2 file: %w", err)
	}
	tmpPath := tmpFile.Name()
	if _, err := tmpFile.Write(frame); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return nil, fmt.Errorf("kvtier: write staging l2 file: %w", err)
	}
	if err := tmpFile.Sync(); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return nil, fmt.Errorf("kvtier: fsync staging l2 file: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return nil, fmt.Errorf("kvtier: close staging l2 file: %w", err)
	}

	snapFile := ""
	var factDigests []string
	if len(meta) > 0 {
		snapFile = meta[0]
		if len(meta) > 1 {
			factDigests = append([]string(nil), meta[1:]...)
		}
	}

	m.mu.Lock()
	var unlinkPaths []string
	finalPath := filepath.Join(m.l2Dir, blockHash+".skkv")
	if err := os.Rename(tmpPath, finalPath); err != nil {
		_ = os.Remove(finalPath)
		if err2 := os.Rename(tmpPath, finalPath); err2 != nil {
			m.mu.Unlock()
			_ = os.Remove(tmpPath)
			return nil, fmt.Errorf("kvtier: commit l2 file rename: %w", err2)
		}
	}

	m.tierEpochSeq++
	tokCopy := make([]int32, len(tokens))
	copy(tokCopy, tokens)
	size := int64(len(frame))
	m.l2Records[blockHash] = &TierRecord{
		BlockHash:       blockHash,
		ParentHash:      parentHash,
		SaltHash:        saltHex,
		Tier:            TierL2NVMe,
		State:           StateReady,
		Epoch:           m.tierEpochSeq,
		Tokens:          tokCopy,
		FactDigests:     factDigests,
		SnapshotFile:    snapFile,
		DiskPath:        finalPath,
		SizeBytes:       size,
		PayloadSHA256:   shaHex,
		SavingJoules:    savingJoules,
		UpdatedAtUnixMs: time.Now().UnixMilli(),
	}
	evicted := m.l2Policy.Admit(S3Entry{
		Key:                blockHash,
		ParentKey:          parentHash,
		Tier:               TierL2NVMe,
		SizeBytes:          size,
		DirectSavingJoules: savingJoules,
	}, m.activeL0BlockSetLocked())
	for _, ev := range evicted {
		if old, ok := m.l2Records[ev]; ok && old.DiskPath != "" && ev != blockHash {
			unlinkPaths = append(unlinkPaths, old.DiskPath)
		}
		delete(m.l2Records, ev)
	}
	m.mu.Unlock()

	for _, p := range unlinkPaths {
		_ = os.Remove(p)
	}
	return evicted, nil
}

// LoadExistingL2Directory scans `l2Dir/*.skkv` at CLI startup so cross-process L2 NVMe checkpoints remain warm.
func (m *Manager) LoadExistingL2Directory(salt ExecutionSalt, blockByteEst int64) int {
	if m.l2Dir == "" {
		return 0
	}
	entries, err := os.ReadDir(m.l2Dir)
	if err != nil {
		return 0
	}
	saltDigest := salt.Digest()
	saltHex := hex.EncodeToString(saltDigest[:16])
	loaded := 0
	for _, de := range entries {
		if de.IsDir() || filepath.Ext(de.Name()) != ".skkv" {
			continue
		}
		bh := de.Name()[:len(de.Name())-len(".skkv")]
		if validateSafeKey(bh) != nil {
			continue
		}
		fullPath := filepath.Join(m.l2Dir, de.Name())
		raw, rErr := os.ReadFile(fullPath)
		if rErr != nil {
			continue
		}
		toks, pay, shaHex, dErr := decodeAndVerifyKVFrame(saltDigest, raw)
		if dErr != nil {
			continue
		}
		var snapFile string
		var factDigests []string
		var prevHash string
		// Parse optional JSON manifest payload if stored by sakiyomi checkpointing.
		if len(pay) > 0 && pay[0] == '{' {
			prevHash, snapFile, factDigests = parseManifestPayload(pay)
		}
		size := int64(len(raw))
		if blockByteEst > size {
			size = blockByteEst
		}
		m.mu.Lock()
		m.tierEpochSeq++
		m.l2Records[bh] = &TierRecord{
			BlockHash:       bh,
			ParentHash:      prevHash,
			SaltHash:        saltHex,
			Tier:            TierL2NVMe,
			State:           StateReady,
			Epoch:           m.tierEpochSeq,
			Tokens:          toks,
			FactDigests:     factDigests,
			SnapshotFile:    snapFile,
			DiskPath:        fullPath,
			SizeBytes:       size,
			PayloadSHA256:   shaHex,
			SavingJoules:    1.5,
			UpdatedAtUnixMs: time.Now().UnixMilli(),
		}
		_ = m.l2Policy.Admit(S3Entry{
			Key:                bh,
			ParentKey:          prevHash,
			Tier:               TierL2NVMe,
			SizeBytes:          size,
			DirectSavingJoules: 1.5,
		}, m.activeL0BlockSetLocked())
		m.mu.Unlock()
		loaded++
	}
	return loaded
}

func parseManifestPayload(pay []byte) (parentHash, snapshotFile string, factDigests []string) {
	// Lightweight zero-reflection scanner for {"parent":"...","snapshot":"...","facts":[...]}
	s := string(pay)
	extractStr := func(key string) string {
		needle := `"` + key + `":"`
		idx := bytes.Index(pay, []byte(needle))
		if idx < 0 {
			return ""
		}
		rest := s[idx+len(needle):]
		end := 0
		for end < len(rest) && rest[end] != '"' {
			end++
		}
		return rest[:end]
	}
	parentHash = extractStr("parent")
	snapshotFile = extractStr("snapshot")
	fIdx := bytes.Index(pay, []byte(`"facts":[`))
	if fIdx >= 0 {
		rest := s[fIdx+len(`"facts":[`):]
		if closeIdx := bytes.IndexByte([]byte(rest), ']'); closeIdx >= 0 {
			inner := rest[:closeIdx]
			cur := ""
			inQ := false
			for i := 0; i < len(inner); i++ {
				if inner[i] == '"' {
					if inQ && cur != "" {
						factDigests = append(factDigests, cur)
						cur = ""
					}
					inQ = !inQ
				} else if inQ {
					cur += string(inner[i])
				}
			}
		}
	}
	return parentHash, snapshotFile, factDigests
}

// LoadVerifiedL2Block reads and cryptographically verifies a READY registered L2 NVMe (.skkv) image
// (never falling back to unregistered or QUARANTINED disk files!).
func (m *Manager) LoadVerifiedL2Block(salt ExecutionSalt, blockHash string) ([]int32, []byte, error) {
	if err := validateSafeKey(blockHash); err != nil {
		return nil, nil, err
	}
	m.mu.RLock()
	rec, ok := m.l2Records[blockHash]
	if !ok || rec.State != StateReady || rec.DiskPath == "" {
		m.mu.RUnlock()
		return nil, nil, fmt.Errorf("kvtier: block %s absent or not READY in L2 ledger", blockHash)
	}
	path := rec.DiskPath
	expectedSHA := rec.PayloadSHA256
	expectedEpoch := rec.Epoch
	m.mu.RUnlock()

	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("kvtier: read l2 file: %w", err)
	}
	tokens, payload, shaHex, err := decodeAndVerifyKVFrame(salt.Digest(), raw)
	if err != nil {
		return nil, nil, err
	}
	if expectedSHA != "" && shaHex != expectedSHA {
		return nil, nil, fmt.Errorf("kvtier: l2 sha256 mismatch (got %s, expected %s)", shaHex, expectedSHA)
	}
	m.mu.Lock()
	if cur, stillOK := m.l2Records[blockHash]; stillOK && cur.State == StateReady && cur.Epoch == expectedEpoch {
		m.l2Policy.RecordHit(blockHash)
	} else {
		m.mu.Unlock()
		return nil, nil, fmt.Errorf("kvtier: block %s invalidated concurrently during L2 read", blockHash)
	}
	m.mu.Unlock()
	return tokens, payload, nil
}

// PromoteL2ToL1 verifies an L2 NVMe block and promotes it into L1 DRAM atomically with epoch check
// so an invalidated L2 block can NEVER resurrect as an immortal rootless L1 block (`TOCTOU` prevention).
func (m *Manager) PromoteL2ToL1(salt ExecutionSalt, blockHash string) error {
	m.mu.RLock()
	rec, ok := m.l2Records[blockHash]
	if !ok || rec.State != StateReady {
		m.mu.RUnlock()
		return fmt.Errorf("kvtier: block %s not READY in L2", blockHash)
	}
	startEpoch := rec.Epoch
	m.mu.RUnlock()

	tokens, payload, err := m.LoadVerifiedL2Block(salt, blockHash)
	if err != nil {
		return err
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	cur, stillOK := m.l2Records[blockHash]
	if !stillOK || cur.State != StateReady || cur.Epoch != startEpoch {
		return fmt.Errorf("kvtier: block %s invalidated before L1 promotion commit", blockHash)
	}
	m.tierEpochSeq++
	saltDigest := salt.Digest()
	saltHex := hex.EncodeToString(saltDigest[:16])
	sum := sha256.Sum256(payload)
	size := int64(len(payload))
	if size <= 0 {
		size = int64(len(tokens) * 4)
	}
	m.l1Records[blockHash] = &TierRecord{
		BlockHash:       blockHash,
		ParentHash:      cur.ParentHash,
		SaltHash:        saltHex,
		Tier:            TierL1DRAM,
		State:           StateReady,
		Epoch:           m.tierEpochSeq,
		Tokens:          append([]int32(nil), tokens...),
		FactDigests:     append([]string(nil), cur.FactDigests...),
		SnapshotFile:    cur.SnapshotFile,
		PayloadBytes:    append([]byte(nil), payload...),
		SizeBytes:       size,
		PayloadSHA256:   hex.EncodeToString(sum[:]),
		SavingJoules:    cur.SavingJoules,
		UpdatedAtUnixMs: time.Now().UnixMilli(),
	}
	evicted := m.l1Policy.Admit(S3Entry{
		Key:                blockHash,
		ParentKey:          cur.ParentHash,
		Tier:               TierL1DRAM,
		SizeBytes:          size,
		DirectSavingJoules: cur.SavingJoules,
	}, m.activeL0BlockSetLocked())
	for _, ev := range evicted {
		delete(m.l1Records, ev)
	}
	return nil
}

// HasAnyResidentBlocks reports in O(slots) whether L0, L1, or L2 holds any READY prefix entries for fast cold-path skipping.
func (m *Manager) HasAnyResidentBlocks() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if len(m.l1Records) > 0 || len(m.l2Records) > 0 {
		return true
	}
	for _, sl := range m.slots {
		if sl.State == StateReady && len(sl.Tokens) > 0 {
			return true
		}
	}
	return false
}

// MaxResidentTokens returns the maximum cached token length currently READY in L0 VRAM (or L1/L2 block chains) for `salt`,
// bounding the maximum budget where already-resident prefix reuse could offset larger prompt lengths in Dinkelbach Pareto pruning.
func (m *Manager) MaxResidentTokens(salt ExecutionSalt) int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	saltDigest := salt.Digest()
	saltHex := hex.EncodeToString(saltDigest[:16])
	maxTok := 0
	for _, sl := range m.slots {
		if sl.State == StateReady && sl.SaltHash == saltHex && len(sl.Tokens) > maxTok {
			maxTok = len(sl.Tokens)
		}
	}
	if l1Est := len(m.l1Records) * m.blockSize; l1Est > maxTok && l1Est <= 2048 {
		maxTok = l1Est
	}
	return maxTok
}

// HasL1Block reports whether a content-addressed `blockHash` is already READY in L1 DRAM for `salt`.
func (m *Manager) HasL1Block(salt ExecutionSalt, blockHash string) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	r, ok := m.l1Records[blockHash]
	if !ok || r.State != StateReady {
		return false
	}
	sd := salt.Digest()
	return r.SaltHash == hex.EncodeToString(sd[:16])
}

// HasL2Block reports whether a content-addressed `blockHash` is already READY on L2 NVMe for `salt` (avoiding redundant fsyncs).
func (m *Manager) HasL2Block(salt ExecutionSalt, blockHash string) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	r, ok := m.l2Records[blockHash]
	if !ok || r.State != StateReady || r.DiskPath == "" {
		return false
	}
	sd := salt.Digest()
	return r.SaltHash == hex.EncodeToString(sd[:16])
}

// SetSlotAnchoredPrefix records that a BPE-exact `n_predict=0` recurrent boundary checkpoint was planted at `prefixLen` on `slotID`.
func (m *Manager) SetSlotAnchoredPrefix(slotID int, prefixLen int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slotID < 0 || slotID >= len(m.slots) {
		return
	}
	if prefixLen > m.slots[slotID].AnchoredPrefixLen {
		m.slots[slotID].AnchoredPrefixLen = prefixLen
	}
}

// HasZoneACheckpoint checks whether `slotID` already holds an `n_predict=0` boundary checkpoint matching `zoneATokens`.
func (m *Manager) HasZoneACheckpoint(slotID int, salt ExecutionSalt, zoneATokens []int32) bool {
	if len(zoneATokens) == 0 {
		return true
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	if slotID < 0 || slotID >= len(m.slots) {
		return false
	}
	sl := m.slots[slotID]
	if sl.State != StateReady {
		return false
	}
	saltDigest := salt.Digest()
	if sl.SaltHash != hex.EncodeToString(saltDigest[:16]) {
		return false
	}
	return sl.AnchoredPrefixLen >= len(zoneATokens)-4 && commonPrefixLen(sl.Tokens, zoneATokens) >= len(zoneATokens)-4
}

// HasUsableCheckpoint reports whether `slotID` already holds a live `n_predict=0` recurrent boundary checkpoint of at least
// `minTokens` matching `promptTokens`, avoiding redundant re-seeding when a subsequent turn admits one additional tail shard.
func (m *Manager) HasUsableCheckpoint(slotID int, salt ExecutionSalt, promptTokens []int32, minTokens int) bool {
	if minTokens <= 0 {
		minTokens = 64
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	if slotID < 0 || slotID >= len(m.slots) {
		return false
	}
	sl := m.slots[slotID]
	if sl.State != StateReady || sl.AnchoredPrefixLen < minTokens {
		return false
	}
	saltDigest := salt.Digest()
	if sl.SaltHash != hex.EncodeToString(saltDigest[:16]) {
		return false
	}
	return commonPrefixLen(sl.Tokens, promptTokens) >= sl.AnchoredPrefixLen-4
}

// MatchBestPrefix inspects live L0 slots, L1 DRAM blocks, and L2 NVMe blocks read-only without mutating S3-FIFO hit counters.
func (m *Manager) MatchBestPrefix(salt ExecutionSalt, tokens []int32) ResidencyMatch {
	m.mu.RLock()
	defer m.mu.RUnlock()

	saltDigest := salt.Digest()
	saltHex := hex.EncodeToString(saltDigest[:16])
	res := ResidencyMatch{
		TotalTokens:    len(tokens),
		BlockSize:      m.blockSize,
		BestL0SlotID:   -1,
		IdleSlotID:     -1,
		EmptySlotID:    -1,
		LRUEvictSlotID: -1,
	}

	// 1. Inspect L0 VRAM slots (exact token-by-token contiguous causal LCP on READY matching-salt slots).
	for _, sl := range m.slots {
		if sl.State == StateAbsent && !sl.PendingErase && res.EmptySlotID == -1 {
			res.EmptySlotID = sl.SlotID
			res.IdleSlotID = sl.SlotID
		}
		if sl.State != StateReady || sl.SaltHash != saltHex {
			continue
		}
		lcp := commonPrefixLen(sl.Tokens, tokens)
		if lcp > res.L0ReusableTokens {
			res.L0ReusableTokens = lcp
			res.BestL0SlotID = sl.SlotID
			res.BestL0SlotEpoch = sl.Epoch
		}
	}
	oldestTsAll := int64(^uint64(0) >> 1)
	oldestEpochAll := uint64(^uint64(0))
	oldestTsNonBest := int64(^uint64(0) >> 1)
	oldestEpochNonBest := uint64(^uint64(0))
	idleNonBest := -1
	for _, sl := range m.slots {
		if sl.State != StateReady || sl.PendingErase {
			continue
		}
		if sl.UpdatedAtUnixMs < oldestTsAll || (sl.UpdatedAtUnixMs == oldestTsAll && sl.Epoch < oldestEpochAll) {
			oldestTsAll = sl.UpdatedAtUnixMs
			oldestEpochAll = sl.Epoch
			res.LRUEvictSlotID = sl.SlotID
		}
		if sl.SlotID != res.BestL0SlotID {
			if sl.UpdatedAtUnixMs < oldestTsNonBest || (sl.UpdatedAtUnixMs == oldestTsNonBest && sl.Epoch < oldestEpochNonBest) {
				oldestTsNonBest = sl.UpdatedAtUnixMs
				oldestEpochNonBest = sl.Epoch
				idleNonBest = sl.SlotID
			}
		}
	}
	if res.IdleSlotID == -1 {
		if idleNonBest >= 0 {
			res.IdleSlotID = idleNonBest
		} else if res.LRUEvictSlotID >= 0 {
			res.IdleSlotID = res.LRUEvictSlotID
		}
	}

	// 2. Inspect L1 DRAM and L2 NVMe chained causal block hashes (strict contiguous prefix from block 0).
	blocks := ComputeChainedBlockHashes(salt, tokens, m.blockSize)
	l1Contig := true
	l2Contig := true
	for i, bh := range blocks {
		if l1Contig {
			if r1, ok := m.l1Records[bh]; ok && r1.State == StateReady && r1.SaltHash == saltHex {
				res.L1ReusableTokens = (i + 1) * m.blockSize
				res.MatchedBlocksL1 = append(res.MatchedBlocksL1, bh)
				if r1.SnapshotFile != "" {
					res.L1SnapshotFile = r1.SnapshotFile
				}
			} else {
				l1Contig = false
			}
		}
		if l2Contig {
			if r2, ok := m.l2Records[bh]; ok && r2.State == StateReady && r2.SaltHash == saltHex {
				res.L2ReusableTokens = (i + 1) * m.blockSize
				res.MatchedBlocksL2 = append(res.MatchedBlocksL2, bh)
				if r2.SnapshotFile != "" {
					res.L2SnapshotFile = r2.SnapshotFile
				}
			} else {
				l2Contig = false
			}
		}
		if !l1Contig && !l2Contig {
			break
		}
	}
	return res
}

// RecordCommittedHits updates S3-FIFO frequency counters strictly upon actual execution commit.
func (m *Manager) RecordCommittedHits(l1Blocks, l2Blocks []string) {
	if len(l1Blocks) == 0 && len(l2Blocks) == 0 {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, bh := range l1Blocks {
		m.l1Policy.RecordHit(bh)
	}
	for _, bh := range l2Blocks {
		m.l2Policy.RecordHit(bh)
	}
}

// TruncateSlotsAtToken truncates L0 slots at `keepTokens` (e.g. when a trailing sub-block tail token mutates).
// Slots truncated to 0 tokens are marked PendingErase/QUARANTINED if markEraseOnZero is true so physical VRAM is wiped.
func (m *Manager) TruncateSlotsAtToken(salt ExecutionSalt, keepTokens int, markEraseOnZero bool) []int {
	if keepTokens < 0 {
		keepTokens = 0
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	saltDigest := salt.Digest()
	saltHex := hex.EncodeToString(saltDigest[:16])
	var truncated []int
	for _, sl := range m.slots {
		if sl.State != StateReady || (saltHex != "" && sl.SaltHash != saltHex) {
			continue
		}
		if len(sl.Tokens) > keepTokens {
			sl.Epoch++
			if keepTokens == 0 {
				sl.Tokens = nil
				sl.BlockHashes = nil
				sl.FactDigests = nil
				if markEraseOnZero {
					sl.State = StateQuarantined
					sl.PendingErase = true
					sl.QuarantineReason = "root prefix invalidated; physical slot erase required"
				} else {
					sl.State = StateAbsent
				}
			} else {
				sl.Tokens = sl.Tokens[:keepTokens]
				numBlk := keepTokens / m.blockSize
				if numBlk < len(sl.BlockHashes) {
					sl.BlockHashes = sl.BlockHashes[:numBlk]
				}
			}
			sl.UpdatedAtUnixMs = time.Now().UnixMilli()
			truncated = append(truncated, sl.SlotID)
		}
	}
	return truncated
}

// InvalidateSubtree removes a mutated block hash and all its causal descendants across L0, L1, and L2,
// truncating matching L0 slots back to the last valid pre-divergence block boundary.
func (m *Manager) InvalidateSubtree(mutatedBlockHash string) (invalidatedBlocks []string, truncatedSlots []int) {
	if mutatedBlockHash == "" {
		return nil, nil
	}
	m.mu.Lock()
	var unlinkPaths []string

	dead := map[string]bool{mutatedBlockHash: true}
	changed := true
	for changed {
		changed = false
		for k, r := range m.l1Records {
			if !dead[k] && dead[r.ParentHash] {
				dead[k] = true
				changed = true
			}
		}
		for k, r := range m.l2Records {
			if !dead[k] && dead[r.ParentHash] {
				dead[k] = true
				changed = true
			}
		}
	}

	for k := range dead {
		invalidatedBlocks = append(invalidatedBlocks, k)
		delete(m.l1Records, k)
		m.l1Policy.removeEntryToGhost(k)
		if r2, ok := m.l2Records[k]; ok {
			if r2.DiskPath != "" {
				unlinkPaths = append(unlinkPaths, r2.DiskPath)
			}
			delete(m.l2Records, k)
			m.l2Policy.removeEntryToGhost(k)
		}
	}
	sort.Strings(invalidatedBlocks)

	for _, sl := range m.slots {
		if sl.State != StateReady {
			continue
		}
		for bi, bh := range sl.BlockHashes {
			if dead[bh] {
				keepTok := bi * m.blockSize
				if keepTok == 0 {
					sl.Epoch++
					sl.State = StateAbsent
					sl.Tokens = nil
					sl.BlockHashes = nil
					sl.FactDigests = nil
				} else {
					sl.Epoch++
					sl.Tokens = sl.Tokens[:keepTok]
					sl.BlockHashes = sl.BlockHashes[:bi]
				}
				sl.UpdatedAtUnixMs = time.Now().UnixMilli()
				truncatedSlots = append(truncatedSlots, sl.SlotID)
				break
			}
		}
	}
	m.mu.Unlock()

	for _, p := range unlinkPaths {
		_ = os.Remove(p)
	}
	return invalidatedBlocks, truncatedSlots
}

// SnapshotStatus returns a point-in-time deep-copied view of all slots and tier counts (safe under `go test -race`).
func (m *Manager) SnapshotStatus() map[string]any {
	m.mu.RLock()
	defer m.mu.RUnlock()
	slotViews := make([]SlotLease, len(m.slots))
	for i, s := range m.slots {
		cp := *s
		cp.Tokens = nil // omit bulky raw token slice in summary telemetry
		if len(s.BlockHashes) > 0 {
			cp.BlockHashes = append([]string(nil), s.BlockHashes...)
		} else {
			cp.BlockHashes = nil
		}
		if len(s.FactDigests) > 0 {
			cp.FactDigests = append([]string(nil), s.FactDigests...)
		} else {
			cp.FactDigests = nil
		}
		slotViews[i] = cp
	}
	return map[string]any{
		"block_size":     m.blockSize,
		"num_vram_slots": len(m.slots),
		"slots":          slotViews,
		"l1_dram_blocks": len(m.l1Records),
		"l1_used_bytes":  m.l1Policy.usedBytes,
		"l2_nvme_blocks": len(m.l2Records),
		"l2_used_bytes":  m.l2Policy.usedBytes,
	}
}

func (m *Manager) activeL0BlockSetLocked() map[string]bool {
	out := make(map[string]bool)
	for _, sl := range m.slots {
		if sl.State != StateReady {
			continue
		}
		for _, bh := range sl.BlockHashes {
			out[bh] = true
		}
	}
	return out
}

func commonPrefixLen(a, b []int32) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

func encodeKVFrame(saltDigest [32]byte, tokens []int32, payload []byte) ([]byte, string, error) {
	if uint64(len(tokens)) > math.MaxUint32 || uint64(len(payload)) > math.MaxUint32 {
		return nil, "", errors.New("kvtier: frame exceeds uint32 length limits")
	}
	var buf bytes.Buffer
	buf.WriteString(kvFileMagic)
	var hdr [10]byte
	binary.LittleEndian.PutUint16(hdr[0:2], kvFileVersion)
	binary.LittleEndian.PutUint32(hdr[2:6], uint32(len(tokens)))
	binary.LittleEndian.PutUint32(hdr[6:10], uint32(len(payload)))
	buf.Write(hdr[:])
	buf.Write(saltDigest[:])
	tokBytes := make([]byte, 4*len(tokens))
	for i, t := range tokens {
		binary.LittleEndian.PutUint32(tokBytes[i*4:(i+1)*4], uint32(t))
	}
	buf.Write(tokBytes)
	buf.Write(payload)

	body := buf.Bytes()
	crc := crc32.ChecksumIEEE(body)
	sum := sha256.Sum256(payload)
	var trl [36]byte
	binary.LittleEndian.PutUint32(trl[0:4], crc)
	copy(trl[4:36], sum[:])

	out := make([]byte, len(body)+len(trl))
	copy(out, body)
	copy(out[len(body):], trl[:])
	return out, hex.EncodeToString(sum[:]), nil
}

func decodeAndVerifyKVFrame(expectedSalt [32]byte, raw []byte) ([]int32, []byte, string, error) {
	const minSize = 8 + 10 + 32 + 36
	if len(raw) < minSize {
		return nil, nil, "", errors.New("kvtier: truncated .skkv frame")
	}
	if string(raw[:8]) != kvFileMagic {
		return nil, nil, "", errors.New("kvtier: invalid .skkv magic header")
	}
	ver := binary.LittleEndian.Uint16(raw[8:10])
	if ver != kvFileVersion {
		return nil, nil, "", fmt.Errorf("kvtier: unsupported .skkv format version %d", ver)
	}
	tokCountU64 := uint64(binary.LittleEndian.Uint32(raw[10:14]))
	payLenU64 := uint64(binary.LittleEndian.Uint32(raw[14:18]))
	expectedTotalU64 := uint64(minSize) + tokCountU64*4 + payLenU64
	maxIntU64 := uint64(^uint(0) >> 1)
	if expectedTotalU64 > maxIntU64 || tokCountU64 > maxIntU64 || payLenU64 > maxIntU64 {
		return nil, nil, "", errors.New("kvtier: .skkv header size overflow")
	}
	if uint64(len(raw)) != expectedTotalU64 {
		return nil, nil, "", fmt.Errorf("kvtier: corrupt .skkv length (got %d, header requires %d)", len(raw), expectedTotalU64)
	}
	tokCount := int(tokCountU64)
	payLen := int(payLenU64)
	bodyEnd := len(raw) - 36
	expectedCRC := binary.LittleEndian.Uint32(raw[bodyEnd : bodyEnd+4])
	if crc32.ChecksumIEEE(raw[:bodyEnd]) != expectedCRC {
		return nil, nil, "", errors.New("kvtier: .skkv CRC32 integrity failure")
	}
	var fileSalt [32]byte
	copy(fileSalt[:], raw[18:50])
	if fileSalt != expectedSalt {
		return nil, nil, "", errors.New("kvtier: .skkv execution salt mismatch (cross-model or cross-scope rejection)")
	}
	tokens := make([]int32, tokCount)
	tokStart := 50
	for i := 0; i < tokCount; i++ {
		tokens[i] = int32(binary.LittleEndian.Uint32(raw[tokStart+i*4 : tokStart+(i+1)*4]))
	}
	payStart := tokStart + tokCount*4
	payload := make([]byte, payLen)
	copy(payload, raw[payStart:payStart+payLen])
	sum := sha256.Sum256(payload)
	if !bytes.Equal(sum[:], raw[bodyEnd+4:bodyEnd+36]) {
		return nil, nil, "", errors.New("kvtier: .skkv payload SHA-256 mismatch")
	}
	return tokens, payload, hex.EncodeToString(sum[:]), nil
}
