//go:build windows

package main

import (
	"os/exec"
	"syscall"
)

const createNoWindow = 0x08000000

func hideWindow(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: createNoWindow}
}

func openWithDefaultApp(path string) error {
	cmd := exec.Command("cmd", "/C", "start", "", path)
	hideWindow(cmd)
	return cmd.Start()
}

func revealInFileManager(path string) error {
	return exec.Command("explorer", "/select,", path).Start()
}
