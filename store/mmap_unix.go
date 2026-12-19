//go:build !windows

package store

import (
	"errors"
	"os"
	"sync"
	"syscall"
)

// MappedFile holds a zero-copy read-only POSIX mmap view on Linux and macOS.
type MappedFile struct {
	mu     sync.RWMutex
	file   *os.File
	mapped []byte
	data   []byte
	closed bool
}

// OpenMmap maps path read-only into the process address space with zero heap copy.
func OpenMmap(path string) (*MappedFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	size64 := st.Size()
	if size64 == 0 {
		return &MappedFile{file: f, data: []byte{}}, nil
	}
	if size64 < 0 || uint64(size64) > uint64(^uint(0)>>1) {
		_ = f.Close()
		return nil, errors.New("store: file exceeds platform address space")
	}
	size := int(size64)
	b, err := syscall.Mmap(int(f.Fd()), 0, size, syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	return &MappedFile{
		file:   f,
		mapped: b,
		data:   b,
	}, nil
}

// Bytes returns the zero-copy read-only byte slice backed by OS virtual memory (or nil once closed).
func (m *MappedFile) Bytes() []byte {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.closed {
		return nil
	}
	return m.data
}

// Close unmaps the POSIX region and closes the file descriptor.
func (m *MappedFile) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil
	}
	m.closed = true
	m.data = nil
	var firstErr error
	if m.mapped != nil {
		if err := syscall.Munmap(m.mapped); err != nil && firstErr == nil {
			firstErr = err
		}
		m.mapped = nil
	}
	if m.file != nil {
		if err := m.file.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.file = nil
	}
	return firstErr
}
