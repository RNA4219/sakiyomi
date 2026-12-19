package store

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// DirLock provides a zero-CGO cross-process exclusive directory lock backed by OS kernel file locks
// (`LockFileEx` on Windows, `flock` on POSIX) so crashed holders unlock automatically without TOCTOU unlink races.
type DirLock struct {
	mu   sync.Mutex
	file *os.File
}

// AcquireDirLock acquires an exclusive kernel file lock in dir, waiting with bounded backoff up to timeout.
func AcquireDirLock(dir string, timeout time.Duration) (*DirLock, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if timeout <= 0 {
		timeout = 15 * time.Second
	}
	lp := filepath.Join(dir, ".sakiyomi.lock")
	f, err := os.OpenFile(lp, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}

	deadline := time.Now().Add(timeout)
	wait := 4 * time.Millisecond
	for {
		if lErr := tryLockFileOS(f); lErr == nil {
			return &DirLock{file: f}, nil
		}
		if time.Now().After(deadline) {
			_ = f.Close()
			return nil, fmt.Errorf("store: dirlock timeout acquiring exclusive lock %s", lp)
		}
		time.Sleep(wait)
		if wait < 64*time.Millisecond {
			wait = time.Duration(float64(wait) * 1.35)
		}
	}
}

// Release unlocks the OS kernel lock and closes the file handle (never unlinking an active lock inode!).
func (l *DirLock) Release() {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.file != nil {
		_ = unlockFileOS(l.file)
		_ = l.file.Close()
		l.file = nil
	}
}
