package store

import (
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// DirLock provides a zero-CGO cross-process exclusive directory lock using atomic O_CREATE|O_EXCL.
type DirLock struct {
	lockPath string
}

// AcquireDirLock acquires an exclusive lock in dir, waiting with bounded backoff up to timeout.
func AcquireDirLock(dir string, timeout time.Duration) (*DirLock, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if timeout <= 0 {
		timeout = 15 * time.Second
	}
	lp := filepath.Join(dir, ".sakiyomi.lock")
	deadline := time.Now().Add(timeout)
	wait := 5 * time.Millisecond

	for {
		f, err := os.OpenFile(lp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err == nil {
			_, _ = fmt.Fprintf(f, "pid=%d time=%d\n", os.Getpid(), time.Now().UnixNano())
			_ = f.Close()
			return &DirLock{lockPath: lp}, nil
		}
		// Recover stale orphan locks older than 60 seconds.
		if st, sErr := os.Stat(lp); sErr == nil && time.Since(st.ModTime()) > 60*time.Second {
			_ = os.Remove(lp)
			continue
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("store: timed out acquiring exclusive lock %s", lp)
		}
		time.Sleep(wait)
		if wait < 80*time.Millisecond {
			wait = time.Duration(float64(wait) * 1.35)
		}
	}
}

// Release removes the lock file.
func (l *DirLock) Release() {
	if l != nil && l.lockPath != "" {
		_ = os.Remove(l.lockPath)
		l.lockPath = ""
	}
}
