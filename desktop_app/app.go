package main

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	wailsruntime "github.com/wailsapp/wails/v2/pkg/runtime"
)

// App owns the local Python backend process and exposes small helpers to the frontend.
type App struct {
	ctx          context.Context
	backendCmd   *exec.Cmd
	backendURL   string
	backendToken string
	client       *http.Client
}

func NewApp() *App {
	port := strings.TrimSpace(os.Getenv("SKRIPTA_PORT"))
	if port == "" {
		port = "8795"
	}
	return &App{
		backendURL:   fmt.Sprintf("http://127.0.0.1:%s", port),
		backendToken: strings.TrimSpace(os.Getenv("SKRIPTA_TOKEN")),
		client:       &http.Client{Timeout: 1500 * time.Millisecond},
	}
}

func (a *App) isBackendAlive() bool {
	resp, err := a.client.Get(a.backendURL + "/api/health")
	if err != nil {
		return false
	}
	_ = resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

// findBackendScript locates desktop_app/backend/api_server.py without any machine-specific paths:
// SKRIPTA_BACKEND (file or folder), then paths relative to the executable, then to the working directory.
func findBackendScript() string {
	var candidates []string
	if env := strings.TrimSpace(os.Getenv("SKRIPTA_BACKEND")); env != "" {
		candidates = append(candidates, env, filepath.Join(env, "api_server.py"), filepath.Join(env, "backend", "api_server.py"))
	}
	if exe, err := os.Executable(); err == nil {
		if resolved, err := filepath.EvalSymlinks(exe); err == nil {
			exe = resolved
		}
		dir := filepath.Dir(exe)
		candidates = append(candidates,
			filepath.Join(dir, "backend", "api_server.py"),
			filepath.Join(dir, "..", "backend", "api_server.py"),
			filepath.Join(dir, "..", "..", "backend", "api_server.py"),
			// macOS bundle: Skripta.app/Contents/MacOS/<exe>
			filepath.Join(dir, "..", "..", "..", "..", "..", "backend", "api_server.py"),
		)
	}
	if wd, err := os.Getwd(); err == nil {
		candidates = append(candidates,
			filepath.Join(wd, "backend", "api_server.py"),
			filepath.Join(wd, "desktop_app", "backend", "api_server.py"),
		)
	}
	for _, c := range candidates {
		if strings.HasSuffix(strings.ToLower(c), ".py") && fileExists(c) {
			if abs, err := filepath.Abs(c); err == nil {
				return abs
			}
			return c
		}
	}
	return ""
}

// pythonCandidates returns interpreter commands in priority order:
// SKRIPTA_PYTHON, a project .venv, the Windows launcher (py -3.11), python, python3.
func pythonCandidates(backendScript string) [][]string {
	var out [][]string
	if env := strings.TrimSpace(os.Getenv("SKRIPTA_PYTHON")); env != "" {
		out = append(out, []string{env})
	}
	repoRoot := filepath.Dir(filepath.Dir(filepath.Dir(backendScript)))
	for _, venv := range []string{".venv", "venv"} {
		if runtime.GOOS == "windows" {
			out = append(out, []string{filepath.Join(repoRoot, venv, "Scripts", "python.exe")})
		} else {
			out = append(out, []string{filepath.Join(repoRoot, venv, "bin", "python")})
		}
	}
	if runtime.GOOS == "windows" {
		out = append(out, []string{"py", "-3.11"}, []string{"py", "-3"})
	}
	out = append(out, []string{"python"}, []string{"python3"})
	return out
}

func resolveCommand(cand []string) ([]string, bool) {
	if len(cand) == 0 {
		return nil, false
	}
	first := cand[0]
	if filepath.IsAbs(first) || strings.ContainsAny(first, `/\`) {
		if fileExists(first) {
			return cand, true
		}
		return nil, false
	}
	if p, err := exec.LookPath(first); err == nil {
		return append([]string{p}, cand[1:]...), true
	}
	return nil, false
}

func (a *App) startBackend() {
	script := findBackendScript()
	if script == "" {
		return
	}
	for _, cand := range pythonCandidates(script) {
		cmdline, ok := resolveCommand(cand)
		if !ok {
			continue
		}
		if a.tryStart(cmdline, script) {
			return
		}
	}
}

// tryStart launches the backend with one interpreter and waits until /api/health answers.
// It returns false when the process exits early (for example, missing Python packages).
func (a *App) tryStart(cmdline []string, script string) bool {
	args := append(append([]string{}, cmdline[1:]...), script)
	cmd := exec.Command(cmdline[0], args...)
	cmd.Dir = filepath.Dir(script)
	cmd.Env = append(os.Environ(), "PYTHONUNBUFFERED=1")
	hideWindow(cmd)
	if err := cmd.Start(); err != nil {
		return false
	}
	exited := make(chan struct{})
	go func() {
		_ = cmd.Wait()
		close(exited)
	}()
	deadline := time.Now().Add(25 * time.Second)
	for time.Now().Before(deadline) {
		if a.isBackendAlive() {
			a.backendCmd = cmd
			return true
		}
		select {
		case <-exited:
			return false
		case <-time.After(150 * time.Millisecond):
		}
	}
	// Still starting (slow disk or first-run imports): keep it and let the UI retry.
	a.backendCmd = cmd
	return true
}

func (a *App) startup(ctx context.Context) {
	a.ctx = ctx
	if a.isBackendAlive() {
		return
	}
	a.startBackend()
}

func (a *App) shutdown(ctx context.Context) {
	if a.backendCmd == nil || a.backendCmd.Process == nil {
		return
	}
	// Ask the backend to free VRAM first, then stop the process we started.
	client := &http.Client{Timeout: 4 * time.Second}
	if req, err := http.NewRequest(http.MethodPost, a.backendURL+"/api/system/shutdown", nil); err == nil {
		req.Header.Set("Content-Type", "application/json")
		if a.backendToken != "" {
			req.Header.Set("X-Skripta-Token", a.backendToken)
		}
		if resp, err := client.Do(req); err == nil {
			_ = resp.Body.Close()
		}
	}
	_ = a.backendCmd.Process.Kill()
}

// GetBackendURL returns the base URL of the local backend.
func (a *App) GetBackendURL() string {
	return a.backendURL
}

// GetBackendToken returns the optional studio token when SKRIPTA_TOKEN is configured.
func (a *App) GetBackendToken() string {
	return a.backendToken
}

// PickModelFile opens a native file dialog for a *.pt checkpoint.
func (a *App) PickModelFile() string {
	path, err := wailsruntime.OpenFileDialog(a.ctx, wailsruntime.OpenDialogOptions{
		Title:   "Select a model checkpoint (.pt)",
		Filters: []wailsruntime.FileFilter{{DisplayName: "PyTorch checkpoint (*.pt)", Pattern: "*.pt"}},
	})
	if err != nil {
		return ""
	}
	return path
}

// PickFolder opens a native folder dialog.
func (a *App) PickFolder() string {
	path, err := wailsruntime.OpenDirectoryDialog(a.ctx, wailsruntime.OpenDialogOptions{Title: "Select a folder"})
	if err != nil {
		return ""
	}
	return path
}

// PickDownloadsDir is kept for older frontends.
func (a *App) PickDownloadsDir() string {
	return a.PickFolder()
}

// OpenFile opens a file with the default application.
func (a *App) OpenFile(path string) error {
	if path == "" {
		return nil
	}
	return openWithDefaultApp(path)
}

// RevealInFolder shows a file in the system file manager.
func (a *App) RevealInFolder(path string) error {
	if path == "" {
		return nil
	}
	return revealInFileManager(path)
}
