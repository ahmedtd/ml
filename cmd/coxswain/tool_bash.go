package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strings"
	"syscall"
	"time"
)

type BashToolInput struct {
	Command        string `json:"command" jsonschema:"the command, which bash runs; it can be several lines"`
	TimeoutSeconds int    `json:"timeoutSeconds,omitempty" jsonschema:"how long it may take; 120 if it's left out, and at most 600"`
	Justification  string `json:"justification" jsonschema:"one sentence on how this serves the user's request"`
}

// BashTool runs commands.
type BashTool struct{}

var _ ReviewedTool = BashTool{}

const (
	bashTimeout    = 120 * time.Second
	maxBashTimeout = 600 * time.Second
)

const BashToolDescription = `Run a command with bash.

It starts in the current directory, which is the scratch directory.  To work on a project elsewhere, start the command with cd and the project's absolute path.  Each call is a new shell, so variables and directory changes don't last.  It has no terminal or input.  Processes left in the background are stopped when it ends.

The user may be asked to approve it, so do one thing at a time, and prefer commands whose effects are plain.  To make or change files in a project, use edit_file instead: writing to one with > or cat would replace what's there.  To run Go code, write it to a file in the scratch directory and use "go run".

The result is the exit status, and then the output and errors together.  If there's a lot, the middle is left out.
`

func (BashTool) Describe() *ToolDescription {
	return &ToolDescription{
		Name:        "bash",
		Description: BashToolDescription,
		InputSchema: schemaFor[BashToolInput](),
	}
}

func (BashTool) parse(input []byte) (in BashToolInput, timeout time.Duration, err error) {
	if in, err = parseInput[BashToolInput](input); err != nil {
		return in, 0, err
	}
	if strings.TrimSpace(in.Command) == "" {
		return in, 0, errors.New("the command is empty")
	}
	timeout = time.Duration(in.TimeoutSeconds) * time.Second
	if timeout <= 0 {
		timeout = bashTimeout
	}
	return in, min(timeout, maxBashTimeout), nil
}

func (t BashTool) Review(env ToolEnv, input []byte) (Action, error) {
	in, _, err := t.parse(input)
	if err != nil {
		return Action{}, err
	}
	return Action{Detail: in.Command, Justification: in.Justification, Facts: replacedFiles(env, in.Command)}, nil
}

// redirection matches where a command writes its output to a file, replacing
// it, with the file in group 1: > file, but not >> file or >&2.  It also
// matches where a command changes directory, with the directory in group 2.
var redirection = regexp.MustCompile(`(?:^|[^>])>\|?[ \t]*("[^"]*"|'[^']*'|[^\s;&|<>()"']+)` +
	`|(?:^|[\n;&|({])[ \t]*cd[ \t]+(?:--[ \t]+)?("[^"]*"|'[^']*'|[^\s;&|<>()"']+)`)

// replacedFiles lists the files that are there, with something in them, that a
// command's redirections would replace.  It follows cd, but it isn't a shell: it
// doesn't find names that have variables in them, say, or know that a cd in
// parentheses ends with them, or find what other commands replace.
func replacedFiles(env ToolEnv, command string) []string {
	var facts []string
	seen := map[string]bool{}
	for _, m := range redirection.FindAllStringSubmatch(command, -1) {
		name := strings.Trim(cmp.Or(m[1], m[2]), `"'`)
		if rest, ok := strings.CutPrefix(name, "$HOME"); ok {
			name = "~" + rest
		}
		path, err := env.path(name)
		if err != nil {
			continue
		}
		if m[2] != "" {
			env.Dir = path
			continue
		}
		if seen[path] {
			continue
		}
		seen[path] = true
		if st, err := os.Stat(path); err == nil && st.Mode().IsRegular() && st.Size() > 0 {
			facts = append(facts, fmt.Sprintf("It would replace %s, which exists, and has %d bytes.", visible(path), st.Size()))
		}
	}
	return facts
}

func (t BashTool) Call(ctx context.Context, env ToolEnv, input []byte) (ToolResult, error) {
	in, timeout, err := t.parse(input)
	if err != nil {
		return ToolResult{}, err
	}
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(runCtx, "bash", "-c", in.Command)
	cmd.Dir = env.Dir
	// The directories that this process is and was in aren't its business.
	cmd.Env = append(cmd.Environ(), "OLDPWD=")
	out := &clippedBuffer{}
	cmd.Stdout, cmd.Stderr = out, out
	// A session of its own, so that it can't use the terminal that this
	// process may have, to ask for a password, say, and so that everything it
	// starts can be stopped.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	stop := func() error { return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) }
	cmd.Cancel = stop
	// Something in the background may keep the output open.
	cmd.WaitDelay = time.Second
	if err := cmd.Start(); err != nil {
		return ToolResult{}, err
	}
	err = cmd.Wait()
	stop()

	status := "exit status 0"
	var exit *exec.ExitError
	switch {
	case ctx.Err() != nil:
		status = "stopped by the user"
	case runCtx.Err() != nil:
		status = fmt.Sprintf("stopped, since it took more than %v", timeout)
	case errors.As(err, &exit):
		status = exit.String() // such as "exit status 1", or "signal: killed"
	case err != nil && !errors.Is(err, exec.ErrWaitDelay):
		return ToolResult{}, err
	}
	text := strings.TrimRight(out.String(), "\n")
	if text == "" {
		text = "(no output)"
	}
	return ToolResult{Text: status + "\n" + text}, nil
}

// clippedBuffer is a Writer that keeps the start and the end of what's written
// to it, as much as it's reasonable to give a model at once.
type clippedBuffer struct {
	head, tail []byte
	dropped    int
}

const (
	clipHead = 6000
	clipTail = 10000
)

func (b *clippedBuffer) Write(p []byte) (int, error) {
	n := len(p)
	k := min(clipHead-len(b.head), len(p))
	b.head = append(b.head, p[:k]...)
	b.tail = append(b.tail, p[k:]...)
	if extra := len(b.tail) - clipTail; extra > 0 {
		b.dropped += extra
		b.tail = append(b.tail[:0], b.tail[extra:]...)
	}
	return n, nil
}

func (b *clippedBuffer) String() string {
	if b.dropped == 0 {
		return strings.ToValidUTF8(string(b.head)+string(b.tail), "\uFFFD")
	}
	return strings.ToValidUTF8(string(b.head), "") +
		fmt.Sprintf("\n\n[… %d bytes left out …]\n\n", b.dropped) +
		strings.ToValidUTF8(string(b.tail), "")
}
