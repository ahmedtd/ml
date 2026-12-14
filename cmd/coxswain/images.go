package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"github.com/ahmedtd/ml/models/llm"
	"github.com/charmbracelet/x/ansi/kitty"
)

// attachment is an image to send with the next message.
type attachment struct {
	name string
	data llm.Image
	cfg  image.Config
}

// readAttachment reads an image file, named as a user might paste it: with
// quotes around it, with a leading ~, or as a file:// URL.
func readAttachment(name string) (attachment, error) {
	name = strings.TrimSpace(name)
	if len(name) >= 2 && (name[0] == '\'' || name[0] == '"') && name[len(name)-1] == name[0] {
		name = name[1 : len(name)-1]
	}
	if u, err := url.Parse(name); err == nil && u.Scheme == "file" {
		name = u.Path
	}
	if rest, ok := strings.CutPrefix(name, "~/"); ok {
		home, err := os.UserHomeDir()
		if err != nil {
			return attachment{}, err
		}
		name = filepath.Join(home, rest)
	}
	if name == "" {
		return attachment{}, fmt.Errorf("usage: /image <file>")
	}
	data, err := os.ReadFile(name)
	if err != nil {
		return attachment{}, err
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return attachment{}, fmt.Errorf("%s: %w", name, err)
	}
	return attachment{name: filepath.Base(name), data: data, cfg: cfg}, nil
}

func (a attachment) String() string {
	return fmt.Sprintf("%s (%d×%d)", a.name, a.cfg.Width, a.cfg.Height)
}

// Kitty graphics: each image is sent to the terminal once, as a virtual
// placement, and shown by cells of Unicode placeholders that say which
// image, and which of its rows and columns, they are.  They're text to
// bubbletea, so they scroll and are cut like any other.
// See https://sw.kovidgoyal.net/kitty/graphics-protocol/#unicode-placeholders.

// maxImageCols and maxImageRows bound the cells an image is shown in.
const (
	maxImageCols = 40
	maxImageRows = 16
)

// kittyImage is an image sent to the terminal.
type kittyImage struct {
	id         int
	cols, rows int
}

// graphics are the images sent to a terminal that has Kitty's graphics, or
// nil if it hasn't.
type graphics struct {
	images map[[32]byte]kittyImage
}

// detectGraphics reports whether the terminal shows Kitty's graphics, with
// Unicode placeholders: mode is "kitty", "off", or "auto", which guesses
// from the environment.  (Through tmux, they'd need passthrough.)
func detectGraphics(mode string) (*graphics, error) {
	switch mode {
	case "kitty":
	case "off":
		return nil, nil
	case "auto":
		kittyLike := os.Getenv("KITTY_WINDOW_ID") != "" || os.Getenv("TERM") == "xterm-kitty" || os.Getenv("TERM_PROGRAM") == "ghostty"
		if !kittyLike || os.Getenv("TMUX") != "" {
			return nil, nil
		}
	default:
		return nil, fmt.Errorf("unknown -graphics %q", mode)
	}
	return &graphics{images: map[[32]byte]kittyImage{}}, nil
}

// send returns the escape sequence that sends an image to the terminal, if
// it hasn't been sent, to be shown in at most width cells across.
func (g *graphics) send(data []byte, width int) (string, error) {
	if g == nil {
		return "", nil
	}
	key := sha256.Sum256(data)
	if _, ok := g.images[key]; ok {
		return "", nil
	}
	// The id is the placeholders' foreground color, of the 256.
	id := len(g.images) + 1
	if id > 255 {
		return "", fmt.Errorf("too many images to show")
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return "", err
	}
	img = shrink(img, 1024)

	// Cells are about twice as tall as they're wide.
	b := img.Bounds()
	cols := min(maxImageCols, max(width, 1))
	rows := max(1, (cols*b.Dy()+b.Dx())/(2*b.Dx()))
	if rows > maxImageRows {
		rows = maxImageRows
		cols = max(1, min(cols, 2*rows*b.Dx()/b.Dy()))
	}
	var buf strings.Builder
	err = kitty.EncodeGraphics(&buf, img, &kitty.Options{
		Action:           kitty.TransmitAndPut,
		Quiet:            2,
		ID:               id,
		Format:           kitty.PNG,
		Transmission:     kitty.Direct,
		Chunk:            true,
		Columns:          cols,
		Rows:             rows,
		VirtualPlacement: true,
	})
	if err != nil {
		return "", err
	}
	g.images[key] = kittyImage{id: id, cols: cols, rows: rows}
	return buf.String(), nil
}

// free deletes the images that were sent from the terminal.
func (g *graphics) free(w io.Writer) {
	if g == nil {
		return
	}
	for _, img := range g.images {
		fmt.Fprintf(w, "\x1b_Ga=d,d=I,q=2,i=%d\x1b\\", img.id)
	}
}

// view returns the placeholders that show an image, or "" if it wasn't
// sent.
func (g *graphics) view(data []byte) string {
	if g == nil {
		return ""
	}
	img, ok := g.images[sha256.Sum256(data)]
	if !ok {
		return ""
	}
	var b strings.Builder
	for r := range img.rows {
		if r > 0 {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "\x1b[38;5;%dm", img.id)
		for c := range img.cols {
			b.WriteRune(kitty.Placeholder)
			b.WriteRune(kitty.Diacritic(r))
			b.WriteRune(kitty.Diacritic(c))
		}
		b.WriteString("\x1b[39m")
	}
	return b.String()
}

// shrink scales an image down, by whole factors, until it's at most size
// pixels on a side, so as not to send a big photo through the terminal.
func shrink(img image.Image, size int) image.Image {
	b := img.Bounds()
	f := max((b.Dx()+size-1)/size, (b.Dy()+size-1)/size)
	if f <= 1 {
		return img
	}
	out := image.NewNRGBA(image.Rect(0, 0, b.Dx()/f, b.Dy()/f))
	for y := range out.Rect.Dy() {
		for x := range out.Rect.Dx() {
			var sum [4]uint32
			for dy := range f {
				for dx := range f {
					r, g, bl, a := img.At(b.Min.X+x*f+dx, b.Min.Y+y*f+dy).RGBA()
					sum[0], sum[1], sum[2], sum[3] = sum[0]+r, sum[1]+g, sum[2]+bl, sum[3]+a
				}
			}
			n := uint32(f * f)
			i := out.PixOffset(x, y)
			// Premultiplied sums, made straight.
			if a := sum[3] / n; a > 0 {
				out.Pix[i+0] = uint8(sum[0] / n * 0xffff / a >> 8)
				out.Pix[i+1] = uint8(sum[1] / n * 0xffff / a >> 8)
				out.Pix[i+2] = uint8(sum[2] / n * 0xffff / a >> 8)
				out.Pix[i+3] = uint8(a >> 8)
			}
		}
	}
	return out
}
