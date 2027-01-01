package main

import (
	"context"
	"encoding/json/v2"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func testEnv(t *testing.T) ToolEnv {
	t.Helper()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return ToolEnv{Dir: dir, Vision: true}
}

func write(t *testing.T, env ToolEnv, name, content string) string {
	t.Helper()
	path := filepath.Join(env.Dir, name)
	if err := os.WriteFile(path, []byte(content), 0o640); err != nil {
		t.Fatal(err)
	}
	return path
}

func toolInput(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestReadFile(t *testing.T) {
	env := testEnv(t)
	var long strings.Builder
	for i := range 1000 {
		fmt.Fprintf(&long, "line %d\n", i+1)
	}
	write(t, env, "short.txt", "one\n\n\tthree") // no newline at the end
	write(t, env, "long.txt", long.String())
	write(t, env, "wide.txt", strings.Repeat("x", 5000)+"\nend\n")
	write(t, env, "empty", "")
	write(t, env, "binary", "a\x00b")
	write(t, env, "latin1", "caf\xe9 au lait")
	png, err := os.ReadFile(shapes)
	if err != nil {
		t.Fatal(err)
	}
	write(t, env, "shapes.dat", string(png)) // known by its contents
	os.Mkdir(filepath.Join(env.Dir, "sub"), 0o755)

	read := func(env ToolEnv, in ReadFileInput) (ToolResult, string) {
		t.Helper()
		r, err := ReadFileTool{}.Call(context.Background(), env, toolInput(t, in))
		if err != nil {
			return r, "error: " + err.Error()
		}
		return r, r.Text
	}
	if _, got := read(env, ReadFileInput{Path: "short.txt"}); got != env.Dir+"/short.txt, lines 1 to 3 of 3\n     1\tone\n     2\t\n     3\t\tthree\n" {
		t.Errorf("short.txt: %q", got)
	}
	for _, tc := range []struct {
		in    ReadFileInput
		wants []string
	}{
		{ReadFileInput{Path: "long.txt"}, []string{"lines 1 to 400 of 1000 (offset 401 goes on)", "   400\tline 400\n"}},
		{ReadFileInput{Path: env.Dir + "/long.txt", Offset: 999, Limit: 5}, []string{"lines 999 to 1000 of 1000\n", "  1000\tline 1000\n"}},
		{ReadFileInput{Path: "long.txt", Offset: 1001}, []string{"error:", "only has 1000 lines"}},
		{ReadFileInput{Path: "wide.txt"}, []string{"x[… 3000 more bytes in this line]\n     2\tend\n"}},
		{ReadFileInput{Path: "empty"}, []string{"is empty"}},
		{ReadFileInput{Path: "binary"}, []string{"error:", "isn't text"}},
		{ReadFileInput{Path: "latin1"}, []string{"error:", "isn't text"}},
		{ReadFileInput{Path: "nope"}, []string{"error:", "no such file"}},
		{ReadFileInput{Path: "."}, []string{"is a directory, with 8 entries", "short.txt\n", "sub/\n"}},
		{ReadFileInput{Path: "/dev/zero"}, []string{"error:", "isn't a regular file"}},
		{ReadFileInput{}, []string{"error:", "the path is empty"}},
	} {
		_, got := read(env, tc.in)
		for _, want := range tc.wants {
			if !strings.Contains(got, want) {
				t.Errorf("%+v: %.300q doesn't have %q", tc.in, got, want)
			}
		}
	}
	if r, got := read(env, ReadFileInput{Path: "long.txt", Limit: 100000}); len(r.Text) > 2*maxTextBytes || !strings.Contains(got, "line 1000") {
		t.Errorf("the whole of long.txt: %d bytes", len(r.Text))
	}
	if r, got := read(env, ReadFileInput{Path: "shapes.dat"}); len(r.Images) != 1 || string(r.Images[0]) != string(png) || !strings.Contains(got, "png image, 1000×700") {
		t.Errorf("image: %q, %d images", got, len(r.Images))
	}
	env.Vision = false
	if r, got := read(env, ReadFileInput{Path: "shapes.dat"}); len(r.Images) != 0 || !strings.Contains(got, "can't see") {
		t.Errorf("image without vision: %q", got)
	}
}

func TestEditFile(t *testing.T) {
	env := testEnv(t)
	const text = "func a() {\n\treturn 1\n}\n\nfunc b() {\n\treturn 1\n}\n"
	path := write(t, env, "a.go", text)
	edit := func(in EditFileInput) (Action, string) {
		t.Helper()
		in.Justification = "because"
		a, err := EditFileTool{}.Review(env, toolInput(t, in))
		r, callErr := EditFileTool{}.Call(context.Background(), env, toolInput(t, in))
		if (err == nil) != (callErr == nil) {
			t.Errorf("%+v: Review gives %v, but Call %v", in, err, callErr)
		}
		if err != nil {
			return a, "error: " + err.Error()
		}
		if a.Justification != "because" {
			t.Errorf("justification %q", a.Justification)
		}
		return a, r.Text
	}
	contents := func(path string) string {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Error(err)
		}
		return string(b)
	}
	for _, tc := range []struct {
		in   EditFileInput
		want string
	}{
		{EditFileInput{Path: "a.go", Old: "return 2", New: "return 3"}, "isn't in"},
		{EditFileInput{Path: "a.go", Old: "return 1", New: "return 3"}, "2 times, at lines 2, 6"},
		{EditFileInput{Path: "a.go", Old: "func b() {\n  return 1", New: "x"}, "line 5 on is the same except for whitespace"},
		{EditFileInput{Path: "a.go", Old: "", New: "x"}, "exists already"},
		{EditFileInput{Path: "a.go", Old: "x", New: "x"}, "are the same"},
		{EditFileInput{Path: "nope", Old: "x", New: "y"}, "doesn't exist"},
		{EditFileInput{Path: ".", Old: "x", New: "y"}, "isn't a regular file"},
		{EditFileInput{Path: "a.go", Old: "zz", New: "00", Hex: true}, "hexadecimal"},
	} {
		if _, got := edit(tc.in); !strings.HasPrefix(got, "error:") || !strings.Contains(got, tc.want) {
			t.Errorf("%+v: %q, want an error with %q", tc.in, got, tc.want)
		}
	}
	if contents(path) != text {
		t.Error("a failed edit changed the file")
	}

	a, got := edit(EditFileInput{Path: "a.go", Old: "func b() {\n\treturn 1", New: "func b() {\n\treturn 2"})
	if want := strings.Replace(text, "b() {\n\treturn 1", "b() {\n\treturn 2", 1); contents(path) != want || !strings.Contains(got, "line(s) 5") {
		t.Errorf("edit: %q, file %q", got, contents(path))
	}
	if !strings.HasPrefix(a.Detail, "--- "+path+"\n+++ "+path+"\n@@") || !strings.Contains(a.Detail, "\n-\treturn 1\n+\treturn 2\n") {
		t.Errorf("detail:\n%s", a.Detail)
	}
	if st, _ := os.Stat(path); st.Mode().Perm() != 0o640 {
		t.Errorf("mode is now %v", st.Mode())
	}
	if _, got := edit(EditFileInput{Path: "a.go", Old: "func", New: "fn", ReplaceAll: true}); strings.Count(contents(path), "fn ") != 2 {
		t.Errorf("replaceAll: %q, %q", got, contents(path))
	}

	// A new file, in a new directory.
	a, _ = edit(EditFileInput{Path: "new/dir/b.txt", New: "hello\n"})
	if contents(env.Dir+"/new/dir/b.txt") != "hello\n" || !strings.HasPrefix(a.Detail, "--- /dev/null\n") || !strings.Contains(a.Detail, "+hello") {
		t.Errorf("new file, detail:\n%s", a.Detail)
	}

	// Through a link, which stays one, and is shown for what it is.
	if err := os.Symlink("a.go", env.Dir+"/link"); err != nil {
		t.Fatal(err)
	}
	a, _ = edit(EditFileInput{Path: "link", Old: "return 2", New: "return 4"})
	if st, _ := os.Lstat(env.Dir + "/link"); st.Mode()&os.ModeSymlink == 0 || !strings.Contains(contents(path), "return 4") || !strings.Contains(a.Detail, "+++ "+path) {
		t.Errorf("edit through a link, detail:\n%s", a.Detail)
	}

	// Bytes.
	bin := write(t, env, "bin", "a\x00\xff\x00b")
	if a, got = edit(EditFileInput{Path: "bin", Old: "00 FF", New: "0102", Hex: true}); contents(bin) != "a\x01\x02\x00b" || !strings.Contains(a.Detail, "offsets [1]") {
		t.Errorf("hex: %q, file %q, detail:\n%s", got, contents(bin), a.Detail)
	}
}

func TestBash(t *testing.T) {
	t.Setenv("OLDPWD", "/")
	env := testEnv(t)
	run := func(ctx context.Context, in BashToolInput) string {
		t.Helper()
		r, err := BashTool{}.Call(ctx, env, toolInput(t, in))
		if err != nil {
			return "error: " + err.Error()
		}
		return r.Text
	}
	bg := context.Background()
	for command, want := range map[string]string{
		"pwd; echo oops >&2":              "exit status 0\n" + env.Dir + "\noops",
		"echo hi\nexit 3":                 "exit status 3\nhi",
		"true":                            "exit status 0\n(no output)",
		`echo "[$OLDPWD]"`:                "exit status 0\n[]",
		"cat":                             "exit status 0\n(no output)", // no input
		"(echo x > /dev/tty) 2>/dev/null": "exit status 1\n(no output)", // or terminal
		" ":                               "error: the command is empty",
	} {
		if got := run(bg, BashToolInput{Command: command}); got != want {
			t.Errorf("%q gives %q, want %q", command, got, want)
		}
	}
	got := run(bg, BashToolInput{Command: "seq 1 20000"})
	if !strings.HasPrefix(got, "exit status 0\n1\n2\n") || !strings.HasSuffix(got, "\n20000") || !strings.Contains(got, "bytes left out") || len(got) > clipHead+clipTail+200 {
		t.Errorf("long output: %d bytes", len(got))
	}

	// What it leaves in the background is stopped, and isn't waited for.
	start := time.Now()
	run(bg, BashToolInput{Command: "(sleep 3; touch late) & echo started"})
	if d := time.Since(start); d > 2500*time.Millisecond {
		t.Errorf("waited %v for the background", d)
	}
	if got := run(bg, BashToolInput{Command: "sleep 30 | cat", TimeoutSeconds: 1}); !strings.HasPrefix(got, "stopped, since it took more than 1s") {
		t.Errorf("timeout: %q", got)
	}
	ctx, cancel := context.WithCancel(bg)
	time.AfterFunc(100*time.Millisecond, cancel)
	if got := run(ctx, BashToolInput{Command: "echo first; sleep 30"}); got != "stopped by the user\nfirst" {
		t.Errorf("cancelled: %q", got)
	}
	time.Sleep(time.Until(start.Add(3500 * time.Millisecond)))
	if _, err := os.Stat(env.Dir + "/late"); err == nil {
		t.Error("the background went on")
	}
}

func TestVisible(t *testing.T) {
	for s, want := range map[string]string{
		"plain\n\ttext é 日本 😀":           "plain\n\ttext é 日本 😀",
		"rm -rf ~\r\x1b[2Kls":            `rm -rf ~\x0d\x1b[2Kls`,
		"a\u202eb\u200bc\u00a0d\u2028":   `a\u202eb\u200bc\u00a0d\u2028`,
		"bad \xff byte, real \uFFFD one": `bad \xff byte, real ` + "\uFFFD one",
		"tag \U000E0041":                 `tag \U000e0041`,
	} {
		if got := visible(s); got != want {
			t.Errorf("visible(%q) = %q, want %q", s, got, want)
		}
	}
}

func TestReplacedFiles(t *testing.T) {
	env := testEnv(t)
	write(t, env, "full", "x")
	write(t, env, "a b", "x")
	write(t, env, "empty", "")
	if err := os.Mkdir(env.Dir+"/sub", 0o755); err != nil {
		t.Fatal(err)
	}
	write(t, env, "sub/inner", "x")
	t.Setenv("HOME", env.Dir)
	for command, want := range map[string]int{
		"echo hi > full":                    1,
		"cat <<'EOF' >full\nfull > x\nEOF":  1,
		"make 2>full":                       1,
		"echo >| full; echo > full":         1,
		"echo > 'a b' && echo > \"./full\"": 2,
		"echo > " + env.Dir + "/full":       1,
		"echo >> full":                      0,
		"echo > empty; echo > new":          0,
		"make >&2; make &> /dev/null":       0,
		"cat full":                          0,
		"cd sub && echo > inner":            1,
		"cd sub && echo > full":             0,
		"cd sub\ncd ..\necho > full":        1,
		"cd " + env.Dir + "/sub; > inner":   1,
		"cd 'sub' && echo > ../full":        1,
		"cd ~/sub && echo > inner":          1,
		"cd \"$HOME/sub\" && echo > inner":  1,
		"cd ~ && echo > full":               1,
		"cd $X && echo > full":              0,
		"echo > full && cd sub":             1,
		"echo abcd sub > full":              1,
	} {
		if got := replacedFiles(env, command); len(got) != want {
			t.Errorf("%q: %q, want %d", command, got, want)
		}
	}
	a, err := BashTool{}.Review(env, toolInput(t, BashToolInput{Command: "echo > full"}))
	if err != nil || len(a.Facts) != 1 || !strings.Contains(a.Facts[0], "/full, which exists, and has 1 bytes") {
		t.Errorf("facts %q, %v", a.Facts, err)
	}
}
