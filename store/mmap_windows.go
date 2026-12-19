//go:build windows

package store

import (
	"errors"
	"os"
	"sync"
	"syscall"
	"unsafe"
)

// MappedFile holds a zero-copy read-only OS virtual memory mapping on Windows.
type MappedFile struct {
	mu     sync.RWMutex
	file   *os.File
	mapH   syscall.Handle
	addr   uintptr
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
	size := st.Size()
	if size == 0 {
		return &MappedFile{file: f, data: []byte{}}, nil
	}
	if size < 0 || uint64(size) > uint64(^uint(0)>>1) {
		_ = f.Close()
		return nil, errors.New("store: file exceeds platform address space")
	}
	low := uint32(uint64(size) & 0xffffffff)
	high := uint32(uint64(size) >> 32)
	h, err := syscall.CreateFileMapping(syscall.Handle(f.Fd()), nil, syscall.PAGE_READONLY, high, low, nil)
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	addr, err := syscall.MapViewOfFile(h, syscall.FILE_MAP_READ, 0, 0, uintptr(size))
	if err != nil {
		_ = syscall.CloseHandle(h)
		_ = f.Close()
		return nil, err
	}
	slice := osAddrToByteSlice(addr, int(size))
	return &MappedFile{
		file: f,
		mapH: h,
		addr: addr,
		data: slice,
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

// Close unmaps the view and closes handles deterministically so Windows allows immediate file removal.
func (m *MappedFile) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil
	}
	m.closed = true
	m.data = nil
	var firstErr error
	if m.addr != 0 {
		if err := syscall.UnmapViewOfFile(m.addr); err != nil && firstErr == nil {
			firstErr = err
		}
		m.addr = 0
	}
	if m.mapH != 0 {
		if err := syscall.CloseHandle(m.mapH); err != nil && firstErr == nil {
			firstErr = err
		}
		m.mapH = 0
	}
	if m.file != nil {
		if err := m.file.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.file = nil
	}
	return firstErr
}

//go:nocheckptr
func osAddrToByteSlice(addr uintptr, n int) []byte {
	// addr is OS virtual memory mapped via MapViewOfFile (outside the Go GC heap, pinned until UnmapViewOfFile).
	p := *(*unsafe.Pointer)(unsafe.Pointer(&addr))
	return unsafe.Slice((*byte)(p), n)
}
