package main

// A simple program demonstrating the text input component from the Bubbles
// component library.

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"github.com/ahmedtd/ml/cmd/internal/accel"
	"image"
	"log"
	"math/rand/v2"
	"os"
	"strings"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/ahmedtd/ml/models/llm/auto"
	"github.com/ahmedtd/ml/models/llm/ollamachat"
	"github.com/google/subcommands"
	"github.com/muesli/reflow/wordwrap"
	"github.com/muesli/reflow/wrap"
	olapi "github.com/ollama/ollama/api"
)

type TUICommand struct {
	backend    string
	model      string
	think      bool
	maxTokens  int
	maxContext int
	graphics   string
	accel      *string
	fp32       bool
}

var _ subcommands.Command = (*TUICommand)(nil)

func (*TUICommand) Name() string {
	return "tui"
}

func (*TUICommand) Synopsis() string {
	return "Run agent loop"
}

func (*TUICommand) Usage() string {
	return ``
}

func (c *TUICommand) SetFlags(f *flag.FlagSet) {
	f.StringVar(&c.backend, "backend", "ollama", `where the model runs: "ollama", through an Ollama server's API, or "local", on the GPU with this repo's models`)
	f.StringVar(&c.model, "model", "", `the model: its name in Ollama (default "gemma4:12b") with -backend ollama, or as cmd/chat's -model takes it (default "Qwen/Qwen3-4B") with -backend local`)
	f.BoolVar(&c.think, "think", true, "let the model reason before it answers, if it can")
	f.IntVar(&c.maxTokens, "max-tokens", 0, "the most tokens in a reply; 0 is as many as fit in the context")
	f.IntVar(&c.maxContext, "context", 8192, "the most tokens in the chat, with -backend local")
	c.accel = accel.Flag(f)
	f.BoolVar(&c.fp32, "fp32", false, "with -backend local, run prompts in fp32 even if the GPU has fast bf16 hardware (slower)")
	f.StringVar(&c.graphics, "graphics", "auto", `how to show images: "kitty", with the Kitty graphics protocol's Unicode placeholders; "off", as their names; or "auto", the first if the terminal looks like it has them`)
}

func (c *TUICommand) Execute(ctx context.Context, f *flag.FlagSet, _ ...interface{}) subcommands.ExitStatus {
	if err := c.do(ctx); err != nil {
		log.Printf("Error: %v", err)
		return subcommands.ExitFailure
	}
	return subcommands.ExitSuccess
}

func (c *TUICommand) do(ctx context.Context) error {
	opts := ConversationOptions{
		Think:     c.think,
		MaxTokens: c.maxTokens,
	}
	tools := []Tool{
		&HTTPTool{},
	}

	var chatter llm.Chatter
	var vision bool
	switch c.backend {
	case "ollama":
		if c.model == "" {
			c.model = "gemma4:12b"
		}
		olClient, err := olapi.ClientFromEnvironment()
		if err != nil {
			return fmt.Errorf("while creating Ollama client: %w", err)
		}
		oc := ollamachat.New(olClient, c.model)
		info, err := oc.Info(ctx)
		if err != nil {
			return fmt.Errorf("while getting the model's details: %w", err)
		}
		opts.Sampler = info.Sampler
		if !info.Thinking {
			opts.Think = false
		}
		if !info.Tools {
			tools = nil
		}
		vision = info.Vision
		chatter = oc

	case "local":
		if c.model == "" {
			c.model = "Qwen/Qwen3-4B"
		}
		acc, closeAcc, desc, err := accel.Open(*c.accel, log.Printf)
		if err != nil {
			return err
		}
		defer closeAcc()
		log.Printf("running on %s", desc)
		m, err := auto.Load(acc, c.model, auto.Options{MaxContext: c.maxContext, FP32: c.fp32})
		if err != nil {
			return fmt.Errorf("while loading %s: %w", c.model, err)
		}
		defer m.Close()
		opts.Sampler = m.Sampler(c.think)
		opts.Sampler.Rand = rand.New(rand.NewPCG(rand.Uint64(), 0))
		chatter = m
		if !m.CanCallTools() {
			tools = nil
		}
		vision = m.CanSeeImages()

	default:
		return fmt.Errorf("unknown -backend %q", c.backend)
	}

	convo := NewConversation(chatter, opts, tools)
	g, err := detectGraphics(c.graphics)
	if err != nil {
		return err
	}

	mdl := &Model{
		convo:    convo,
		vision:   vision,
		graphics: g,
	}

	p := tea.NewProgram(mdl)
	_, err = p.Run()
	g.free(os.Stdout)
	if err != nil {
		return fmt.Errorf("while running TUI: %w", err)
	}

	return nil
}

type (
	errMsg error
)

type Model struct {
	ready         bool
	width, height int

	messagePane MessagePaneModel
	textInput   textinput.Model

	err      error
	quitting bool

	convo *Conversation
	// vision is whether the model can see images, and pending, the images
	// to send with the next message.
	vision  bool
	pending []attachment
	// graphics shows images, if the terminal can.
	graphics *graphics
}

func (m Model) Init() tea.Cmd {
	return tea.Batch(
		textinput.Blink,
		convoWaitForChangeCmd(m.convo),
	)
}

func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var cmd tea.Cmd
	var cmds []tea.Cmd

	if m.ready {
		m.textInput, cmd = m.textInput.Update(msg)
		cmds = append(cmds, cmd)

		m.messagePane, cmd = m.messagePane.Update(msg)
		cmds = append(cmds, cmd)
	}

	switch msg := msg.(type) {
	case tea.KeyPressMsg:
		switch msg.String() {
		case "enter":
			input := m.textInput.Value()
			if strings.TrimSpace(input) == "" {
				break
			}
			m.err = nil
			if strings.HasPrefix(input, "/") {
				m.textInput.Reset()
				cmds = append(cmds, m.command(input))
				break
			}
			var images []llm.Image
			for _, a := range m.pending {
				images = append(images, a.data)
			}
			m.convo.AddUserMessage(input, images...)
			m.textInput.Reset()
			m.pending = nil
			cmds = append(cmds, pumpConvoCmd(m.convo))

		case "esc":
			// Stop the reply being generated, if there is one, or quit.
			if m.convo.Pumping() {
				m.convo.Cancel()
				break
			}
			m.quitting = true
			cmds = append(cmds, tea.Quit)

		case "ctrl+c":
			m.convo.Cancel()
			m.quitting = true
			cmds = append(cmds, tea.Quit)
		}

	case tea.WindowSizeMsg:
		if !m.ready {
			m.textInput = textinput.New()
			m.textInput.Prompt = "> "
			m.textInput.Placeholder = "Input"
			m.textInput.SetVirtualCursor(true)
			cmds = append(cmds, m.textInput.Focus())
			m.textInput.CharLimit = 1024
			m.textInput.SetWidth(20)

			m.messagePane = MessagePaneModel{
				Width:  msg.Width,
				Height: msg.Height - 2,
			}

			m.ready = true
		}

		m.width = msg.Width
		m.height = msg.Height

		// Leave room for the status line and the input bar.
		m.messagePane.Height = msg.Height - lipgloss.Height(m.textInput.View()) - 2
		m.messagePane.Width = msg.Width

		m.textInput.SetWidth(m.width)

	case convoChangeEvt:
		history := m.convo.MessageHistory()
		m.messagePane.Cards = makeMessageCards(history, m.graphics)
		cmds = append(cmds, convoWaitForChangeCmd(m.convo))

	case pumpFinishedMsg:
		m.err = msg.err
	}

	return m, tea.Batch(cmds...)
}

// command runs a slash command.
func (m *Model) command(input string) tea.Cmd {
	name, arg, _ := strings.Cut(input, " ")
	switch name {
	case "/image":
		if !m.vision {
			m.err = errors.New("the model can't see images")
			return nil
		}
		a, err := readAttachment(arg)
		if err != nil {
			m.err = err
			return nil
		}
		m.pending = append(m.pending, a)
		// The prefix is "user> ".
		seq, err := m.graphics.send(a.data, m.width-6)
		if err != nil {
			m.err = err
			return nil
		}
		if seq != "" {
			return tea.Raw(seq)
		}
	case "/clear":
		m.pending = nil
	default:
		m.err = fmt.Errorf("unknown command %s: there are /image <file>, which sends an image with the next message, and /clear, which unsends them", name)
	}
	return nil
}

type pumpFinishedMsg struct {
	err error
}

func pumpConvoCmd(convo *Conversation) tea.Cmd {
	return func() tea.Msg {
		ctx := context.Background()
		if err := convo.Pump(ctx); err != nil {
			return pumpFinishedMsg{err: err}
		}
		return pumpFinishedMsg{}
	}
}

type convoChangeEvt struct {
}

// subscribeConvoCmd waits for a single event to be read from chan, then reports
// it back to the main update loop as a bubbletea msg.  The main loop then runs
// subscribeConvoCmd again.
func convoWaitForChangeCmd(convo *Conversation) tea.Cmd {
	return func() tea.Msg {
		convo.WaitForChange()
		return convoChangeEvt{}
	}
}

var (
	roleStyle     = lipgloss.NewStyle().Bold(true)
	thinkingStyle = lipgloss.NewStyle().Faint(true).Italic(true)
	toolCallStyle = lipgloss.NewStyle().Foreground(lipgloss.Color("6"))
	toolStyle     = lipgloss.NewStyle().Faint(true)
	statusStyle   = lipgloss.NewStyle().Faint(true)
	errorStyle    = lipgloss.NewStyle().Foreground(lipgloss.Color("1"))
)

// maxToolLines is the most lines of a tool's result that are shown.
const maxToolLines = 8

func (m Model) View() tea.View {
	var v tea.View
	v.AltScreen = true                    // use the full size of the terminal in its "alternate screen buffer"
	v.MouseMode = tea.MouseModeCellMotion // turn on mouse support so we can track the mouse wheel
	if !m.ready {
		v.SetContent("\n  Initializing...")
		return v
	}

	v.SetContent(lipgloss.JoinVertical(
		lipgloss.Left,
		m.messagePane.View(),
		m.statusView(),
		m.textInput.View(),
	))

	return v
}

func makeMessageCards(msgs []llm.Message, g *graphics) []MessageCardModel {
	var cards []MessageCardModel
	for _, msg := range msgs {
		var images []string
		for _, img := range msg.Images {
			view := g.view(img)
			if view == "" {
				view = "[image]"
				if cfg, kind, err := image.DecodeConfig(bytes.NewReader(img)); err == nil {
					view = fmt.Sprintf("[%s image, %d×%d]", kind, cfg.Width, cfg.Height)
				}
			}
			images = append(images, view)
		}
		card := MessageCardModel{
			Images:           images,
			Role:             string(msg.Role),
			Thinking:         msg.Thinking,
			Content:          msg.Content,
			ToolResponseID:   msg.ToolCallID,
			ToolResponseName: msg.ToolName,
		}
		for _, tc := range msg.ToolCalls {
			card.ToolCalls = append(card.ToolCalls, ToolCallModel{
				ID:   tc.ID,
				Name: tc.Name,
				Args: string(tc.Arguments),
			})
		}
		cards = append(cards, card)
	}
	return cards
}

// statusView is a line that says whether a reply is being generated, or what
// went wrong with the last one.
func (m Model) statusView() string {
	switch {
	case m.convo.Pumping():
		return statusStyle.Render("generating… (esc to stop)")
	case errors.Is(m.err, context.Canceled):
		return statusStyle.Render("stopped")
	case m.err != nil:
		return errorStyle.Render(truncate("error: "+m.err.Error(), m.width))
	case len(m.pending) > 0:
		names := make([]string, len(m.pending))
		for i, a := range m.pending {
			names[i] = a.String()
		}
		return statusStyle.Render(truncate("with the next message: "+strings.Join(names, ", ")+" (/clear to unsend)", m.width))
	}
	return ""
}

// truncate cuts s to its first line, and to at most width cells.
func truncate(s string, width int) string {
	s, _, _ = strings.Cut(s, "\n")
	if lipgloss.Width(s) <= width {
		return s
	}
	r := []rune(s)
	for len(r) > 0 && lipgloss.Width(string(r))+1 > width {
		r = r[:len(r)-1]
	}
	return string(r) + "…"
}

type MessagePaneModel struct {
	Height int
	Width  int

	Cards []MessageCardModel

	// Scroll is anchored to the bottom of the pane.  The line index counts
	// backwards from the bottom of the most recent message.
	ScrollCoordCardIndex int
	ScrollCoordLineIndex int
}

func (m MessagePaneModel) Update(msg tea.Msg) (MessagePaneModel, tea.Cmd) {
	return m, tea.Batch()
}

func (m MessagePaneModel) View() string {
	wantMessageLines := m.Height

	var renderedLines []string

	for _, card := range m.Cards {
		text := card.View(m.Width)
		for line := range strings.Lines(text) {
			renderedLines = append(renderedLines, line)
		}
	}

	if len(renderedLines) < wantMessageLines {
		var additionalLines []string
		for i := 0; i < wantMessageLines-len(renderedLines); i++ {
			additionalLines = append(additionalLines, "\n")
		}
		renderedLines = append(additionalLines, renderedLines...)
	} else if len(renderedLines) > wantMessageLines {
		renderedLines = renderedLines[len(renderedLines)-wantMessageLines:]
	}

	return strings.Join(renderedLines, "")
}

type MessageCardModel struct {
	Role string

	Thinking string
	Content  string
	// Images are the message's images, shown as text.
	Images []string

	ToolCalls []ToolCallModel

	ToolResponseID   string
	ToolResponseName string
}

func (m MessageCardModel) View(width int) string {
	prefix := m.Role + "> "
	if m.ToolResponseName != "" {
		prefix = m.Role + "[" + m.ToolResponseName + "]> "
	}
	w := max(width-lipgloss.Width(prefix), 10)
	fill := func(text string) string {
		return wrap.String(wordwrap.String(strings.TrimSpace(text), w), w)
	}

	var sections []string
	sections = append(sections, m.Images...)
	if m.Thinking != "" {
		sections = append(sections, thinkingStyle.Render(fill(m.Thinking)))
	}
	if m.Content != "" {
		content := fill(m.Content)
		if m.Role == string(llm.Tool) {
			lines := strings.Split(content, "\n")
			if len(lines) > maxToolLines {
				lines = append(lines[:maxToolLines], fmt.Sprintf("… (%d more lines)", len(lines)-maxToolLines))
			}
			content = toolStyle.Render(strings.Join(lines, "\n"))
		}
		sections = append(sections, content)
	}
	for _, tc := range m.ToolCalls {
		sections = append(sections, toolCallStyle.Render(fill("→ "+tc.Name+" "+tc.Args)))
	}

	rendered := lipgloss.JoinHorizontal(lipgloss.Top, roleStyle.Render(prefix), strings.Join(sections, "\n"))
	if !strings.HasSuffix(rendered, "\n") {
		rendered += "\n"
	}
	return rendered
}

type ToolCallModel struct {
	ID   string
	Name string
	Args string
}
