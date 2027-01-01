package main

// The terminal user interface: a side panel that lists the conversations, and
// one of them, with a line to add to it.

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"image"
	"io"
	"log"
	"math"
	"os"
	"slices"
	"strings"

	"charm.land/bubbles/v2/textarea"
	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/ahmedtd/ml/models/llm"
	"github.com/charmbracelet/x/ansi"
	"github.com/google/subcommands"
	"github.com/muesli/reflow/wordwrap"
	"github.com/muesli/reflow/wrap"
)

type TUICommand struct {
	sessions sessionFlags
	graphics string
}

var _ subcommands.Command = (*TUICommand)(nil)

func (*TUICommand) Name() string {
	return "tui"
}

func (*TUICommand) Synopsis() string {
	return "Run the agent loop in the terminal"
}

func (*TUICommand) Usage() string {
	return `Enter sends, and Esc stops a reply, or quits.  Tab goes to the list of
conversations and back, and Ctrl+N starts a new one.  PgUp, PgDn and the
mouse wheel scroll.  Ctrl+O opens the system
prompt and the tools, to edit the prompt if the conversation hasn't started.
Ctrl+Y allows what the model wants to do, when it asks, and Ctrl+X denies it.  There are commands too:
/model [local|ollama] <name>, /model, which lists them, /image <file>, /clear, and /compact [focus], which replaces the start of the
conversation with a summary, for the model.  The bar shows how near it is to
that being done by itself.

`
}

func (c *TUICommand) SetFlags(f *flag.FlagSet) {
	c.sessions.SetFlags(f)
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
	g, err := detectGraphics(c.graphics)
	if err != nil {
		return err
	}
	sessions, err := c.sessions.open()
	if err != nil {
		return err
	}
	defer sessions.Close()

	// The screen is the program's: errors that matter are shown in it.
	log.SetOutput(io.Discard)
	defer log.SetOutput(os.Stderr)
	p := tea.NewProgram(newModel(sessions, g))
	_, err = p.Run()
	g.free(os.Stdout)
	if err != nil {
		return fmt.Errorf("while running TUI: %w", err)
	}

	return nil
}

// focus is what keys go to.
type focus int

const (
	focusInput focus = iota
	focusList
	focusSystem // the system prompt's editor
)

type Model struct {
	ready         bool
	width, height int

	textInput textinput.Model
	focus     focus

	sessions *Sessions
	// convo is the conversation that's shown, snap its state, and list all of
	// them, as of the last refresh.
	convo       *Conversation
	snap        Snapshot
	cards       []MessageCardModel
	list        []Summary
	listChanged <-chan struct{}
	// switched is closed when convo changes, for the command that waits for
	// changes to it.
	switched chan struct{}

	// scroll is how many lines the conversation is scrolled up from its end.
	scroll int

	// showSystem is whether the whole system prompt is shown, and
	// systemEditor edits it while focus is focusSystem.
	showSystem   bool
	systemEditor textarea.Model

	// err and notice are shown until the next thing the user does.
	err      error
	notice   string
	quitting bool

	// pending are the images to send with the next message, and drafts what
	// was being written in the conversations that aren't shown, by ID.
	pending []attachment
	drafts  map[string]draft
	// graphics shows images, if the terminal can.
	graphics *graphics
}

type draft struct {
	text    string
	pending []attachment
}

func newModel(sessions *Sessions, g *graphics) Model {
	m := Model{
		sessions: sessions,
		convo:    sessions.New(),
		switched: make(chan struct{}),
		drafts:   map[string]draft{},
		graphics: g,
	}
	m.textInput = textinput.New()
	m.textInput.Prompt = "> "
	m.textInput.Placeholder = "Input"
	m.textInput.SetVirtualCursor(true)
	m.textInput.CharLimit = 1024
	m.textInput.Focus()
	m.systemEditor = textarea.New()
	m.systemEditor.ShowLineNumbers = false
	m.systemEditor.CharLimit = 0
	m.refresh()
	return m
}

func (m Model) Init() tea.Cmd {
	return tea.Batch(textinput.Blink, m.waitCmd())
}

// refreshMsg says that the conversation, or the list, may have changed.
type refreshMsg struct{}

// waitCmd waits for a change to what the last refresh read.  One is always
// running: each refreshMsg starts the next.
func (m *Model) waitCmd() tea.Cmd {
	changed, listChanged, switched := m.snap.Changed, m.listChanged, m.switched
	return func() tea.Msg {
		select {
		case <-changed:
		case <-listChanged:
		case <-switched:
		}
		return refreshMsg{}
	}
}

// refresh reads the conversation and the list.  Its command sends images that
// haven't been to the terminal.
func (m *Model) refresh() tea.Cmd {
	// Before the list, so as not to miss changes after it.
	m.listChanged = m.sessions.Changed()
	m.list = m.sessions.List()
	m.snap = m.convo.Snapshot()
	var seqs strings.Builder
	for _, msg := range m.snap.Messages {
		for _, img := range msg.Images {
			// One that can't be sent is shown as text.
			seq, _ := m.graphics.send(img, m.paneWidth()-6)
			seqs.WriteString(seq)
		}
	}
	m.cards = append([]MessageCardModel{m.systemCard(), m.toolsCard()}, makeMessageCards(m.snap.Messages, m.graphics)...)
	for i, a := range m.snap.Approvals {
		// After the system prompt and the tools.
		m.cards[2+i].Approval = approvalView(a)
	}
	// From the last one, so that the places of those before it don't change.
	for i, k := range slices.Backward(m.snap.Compactions) {
		text := fmt.Sprintf("about %s → %s tokens", shortCount(k.Before), shortCount(k.After))
		if i == len(m.snap.Compactions)-1 {
			text += "; of what's above, the model now has your messages, and this summary that it wrote"
			if m.showSystem {
				text += ":\n" + k.Summary
			} else {
				text += " (ctrl+o shows it)"
			}
		}
		m.cards = slices.Insert(m.cards, 2+min(k.Until, len(m.snap.Messages)), MessageCardModel{Role: "compacted", Thinking: text})
	}
	if a := m.snap.Pending; a != nil {
		m.cards = append(m.cards, MessageCardModel{
			Role:     "allow " + a.Tool + "?",
			Approval: approvalView(a),
			Content:  a.Detail,
		})
	}
	for _, c := range makeMessageCards(m.snap.Queued, m.graphics) {
		c.Role += " (queued)"
		m.cards = append(m.cards, c)
	}
	if seqs.Len() > 0 {
		return tea.Raw(seqs.String())
	}
	return nil
}

// approvalView is how the approval of an action is going, or went, and the
// model's justification of it.
func approvalView(a *Approval) string {
	var lines []string
	if a.Justification != "" {
		lines = append(lines, "the model says: "+a.Justification)
	}
	for _, f := range a.Facts {
		lines = append(lines, "! "+f)
	}
	switch {
	case a.Reviewing:
		lines = append(lines, "review: …")
	case a.Verdict != "":
		lines = append(lines, "review: "+string(a.Verdict)+" – "+a.Reason)
	}
	if a.Decision != "" {
		lines = append(lines, "you "+string(a.Decision)+" this")
	}
	return strings.Join(lines, "\n")
}

// systemCard is the system prompt, as the first message: its start, unless
// showSystem.
func (m *Model) systemCard() MessageCardModel {
	text := strings.TrimSpace(m.snap.System)
	if text == "" {
		text = "(none)"
	}
	hint := "ctrl+o shows it"
	if !m.snap.Started {
		hint = "ctrl+o edits it"
	}
	if !m.showSystem {
		text = truncate(strings.Join(strings.Fields(text), " "), 40)
	} else {
		hint = "ctrl+o hides it"
	}
	return MessageCardModel{Role: string(llm.System), Thinking: text + " (" + hint + ")"}
}

// toolsCard is the tools that the model is given along with the system prompt:
// their names, unless that's shown or being edited.
func (m *Model) toolsCard() MessageCardModel {
	tools, known := m.sessions.models.toolsFor(m.snap.Model)
	specs, err := toolSpecs(tools)
	if err != nil {
		return MessageCardModel{Role: "tools", Thinking: "error: " + err.Error()}
	}
	var texts []string
	for _, t := range specs {
		if m.showSystem || m.focus == focusSystem {
			texts = append(texts, t.Name+": "+strings.TrimSpace(t.Description)+"\n\nArguments:\n"+indentJSON(t.Parameters))
		} else {
			texts = append(texts, t.Name)
		}
	}
	text := strings.Join(texts, "\n")
	switch {
	case len(specs) == 0:
		text = "none: the model can't call them"
	case !known:
		text += " (if the model can call them)"
	}
	return MessageCardModel{Role: "tools", Thinking: text}
}

// show goes to another conversation.
func (m *Model) show(c *Conversation) tea.Cmd {
	if c == m.convo {
		return nil
	}
	m.drafts[m.convo.id] = draft{m.textInput.Value(), m.pending}
	d := m.drafts[c.id]
	m.textInput.SetValue(d.text)
	m.textInput.CursorEnd()
	m.pending = d.pending
	m.convo = c
	m.showSystem = false
	m.scroll = 0
	m.err, m.notice = nil, ""
	close(m.switched)
	m.switched = make(chan struct{})
	return m.refresh()
}

// move goes to the conversation n places down the list.
func (m *Model) move(n int) tea.Cmd {
	i := slices.IndexFunc(m.list, func(s Summary) bool { return s.ID == m.convo.id })
	i = min(max(i+n, 0), len(m.list)-1)
	c, err := m.sessions.Get(m.list[i].ID)
	if err != nil {
		m.err = err
		return nil
	}
	return m.show(c)
}

// toggleSystem shows or hides the system prompt, in an editor if it can be
// edited.  Hiding that changes it.
func (m *Model) toggleSystem() tea.Cmd {
	var cmd tea.Cmd
	switch {
	case m.focus == focusSystem:
		m.err = m.convo.SetSystem(m.systemEditor.Value())
		m.systemEditor.Blur()
		m.focus = focusInput
		cmd = m.textInput.Focus()
	case !m.snap.Started:
		m.showSystem = false
		m.systemEditor.SetValue(m.snap.System)
		m.textInput.Blur()
		m.focus = focusSystem
		cmd = m.systemEditor.Focus()
	default:
		m.showSystem = !m.showSystem
	}
	cmd = tea.Batch(cmd, m.refresh())
	m.scroll = 0
	if m.showSystem {
		// They're at the top.
		m.scrollBy(math.MaxInt / 2)
	}
	return cmd
}

// scrollBy scrolls the conversation up by n lines, or down if it's negative, as
// far as it goes.
func (m *Model) scrollBy(n int) {
	pane, _ := m.pane()
	m.scroll = min(max(m.scroll+n, 0), max(len(pane.lines())-pane.Height, 0))
}

func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var cmds []tea.Cmd
	switch msg := msg.(type) {
	case tea.KeyPressMsg:
		if msg.String() == "ctrl+c" {
			m.quitting = true
			return m, tea.Quit
		}
		if !m.ready {
			return m, nil
		}
		cmd, handled := m.key(msg.String())
		if handled {
			return m, cmd
		}

	case tea.WindowSizeMsg:
		m.ready = true
		m.width = msg.Width
		m.height = msg.Height
		m.textInput.SetWidth(m.paneWidth() - 3)
		m.systemEditor.SetWidth(m.paneWidth())
		m.systemEditor.SetHeight(max(3, m.height/3))

	case tea.MouseWheelMsg:
		switch msg.Button {
		case tea.MouseWheelUp:
			m.scrollBy(3)
		case tea.MouseWheelDown:
			m.scrollBy(-3)
		}

	case refreshMsg:
		cmds = append(cmds, m.refresh(), m.waitCmd())

	case setModelMsg:
		m.err, m.notice = msg.err, ""
		if msg.err == nil {
			m.notice = "the model is now " + msg.ref.String()
		}

	case modelsMsg:
		lines := []string{"models that are installed, for /model:"}
		for _, ref := range msg.refs {
			lines = append(lines, "  "+ref.String())
		}
		if len(msg.refs) == 0 {
			lines = append(lines, "  none found")
		}
		m.notice = strings.Join(lines, "\n")
	}

	var cmd tea.Cmd
	m.textInput, cmd = m.textInput.Update(msg)
	cmds = append(cmds, cmd)
	m.systemEditor, cmd = m.systemEditor.Update(msg)
	cmds = append(cmds, cmd)
	return m, tea.Batch(cmds...)
}

// key handles a key press, if it isn't for the text that has the focus.
func (m *Model) key(key string) (cmd tea.Cmd, handled bool) {
	switch {
	case m.focus == focusSystem:
		if key == "esc" || key == "ctrl+o" {
			return m.toggleSystem(), true
		}
		return nil, false
	case key == "ctrl+y" || key == "ctrl+x":
		if a := m.snap.Pending; a != nil {
			m.err = m.convo.Decide(a.ID, key == "ctrl+y")
		}
		return nil, true
	case key == "pgup" || key == "pgdown":
		pane, _ := m.pane()
		n := max(pane.Height-1, 1)
		if key == "pgdown" {
			n = -n
		}
		m.scrollBy(n)
		return nil, true
	case key == "ctrl+n":
		m.focusOn(focusInput)
		return m.show(m.sessions.New()), true
	case key == "ctrl+o":
		m.focusOn(focusInput)
		return m.toggleSystem(), true
	case key == "tab":
		if m.focus == focusInput {
			m.focusOn(focusList)
		} else {
			m.focusOn(focusInput)
		}
		return nil, true
	case m.focus == focusList:
		switch key {
		case "up", "k":
			return m.move(-1), true
		case "down", "j":
			return m.move(1), true
		case "enter", "esc":
			m.focusOn(focusInput)
		}
		return nil, true
	}

	switch key {
	case "enter":
		input := m.textInput.Value()
		if strings.TrimSpace(input) == "" {
			return nil, true
		}
		m.err, m.notice = nil, ""
		if strings.HasPrefix(input, "/") {
			m.textInput.Reset()
			return m.command(input), true
		}
		var images []llm.Image
		for _, a := range m.pending {
			images = append(images, a.data)
		}
		if m.err = m.sessions.Send(m.convo, input, images...); m.err != nil {
			return nil, true
		}
		m.textInput.Reset()
		m.pending = nil
		m.scroll = 0
		return nil, true

	case "esc":
		// Stop the reply being generated, if there is one, or quit.
		if m.convo.Pumping() {
			m.convo.Cancel()
			return nil, true
		}
		m.quitting = true
		return tea.Quit, true
	}
	return nil, false
}

func (m *Model) focusOn(f focus) {
	m.focus = f
	if f == focusInput {
		m.textInput.Focus()
	} else {
		m.textInput.Blur()
	}
}

type setModelMsg struct {
	ref ModelRef
	err error
}

type modelsMsg struct{ refs []ModelRef }

// command runs a slash command.
func (m *Model) command(input string) tea.Cmd {
	name, arg, _ := strings.Cut(input, " ")
	switch name {
	case "/image":
		if can, known := m.sessions.models.vision(m.snap.Model); known && !can {
			m.err = errors.New("the model can't see images")
			return nil
		}
		a, err := readAttachment(arg)
		if err != nil {
			m.err = err
			return nil
		}
		m.pending = append(m.pending, a)
	case "/clear":
		m.pending = nil
	case "/compact":
		m.err = m.sessions.Compact(m.convo, arg)
	case "/model":
		sessions, convo := m.sessions, m.convo
		if strings.TrimSpace(arg) == "" {
			m.notice = "looking for models…"
			return func() tea.Msg { return modelsMsg{sessions.models.available(context.Background())} }
		}
		ref, err := ParseModelRef(arg, m.snap.Model.Backend)
		if err != nil {
			m.err = err
			return nil
		}
		m.notice = "checking the model…"
		return func() tea.Msg { return setModelMsg{ref, sessions.SetModel(context.Background(), convo, ref)} }
	default:
		m.err = fmt.Errorf("unknown command %s: there are /model [local|ollama] <name>, or /model to list them; /image <file>, which sends an image with the next message; /clear, which unsends them; and /compact [focus], which replaces the start of the conversation with a summary, for the model", name)
	}
	return nil
}

var (
	roleStyle     = lipgloss.NewStyle().Bold(true)
	thinkingStyle = lipgloss.NewStyle().Faint(true).Italic(true)
	toolCallStyle = lipgloss.NewStyle().Foreground(lipgloss.Color("6"))
	toolStyle     = lipgloss.NewStyle().Faint(true)
	statusStyle   = lipgloss.NewStyle().Faint(true)
	warningStyle  = lipgloss.NewStyle().Foreground(lipgloss.Color("3"))
	errorStyle    = lipgloss.NewStyle().Foreground(lipgloss.Color("1"))
	panelStyle    = lipgloss.NewStyle().Border(lipgloss.NormalBorder(), false, true, false, false).BorderForeground(lipgloss.Color("8"))
	currentStyle  = lipgloss.NewStyle().Bold(true)
	selectedStyle = lipgloss.NewStyle().Bold(true).Reverse(true)
)

// maxToolLines is the most lines of a tool's result that are shown.
const maxToolLines = 8

const (
	// panelWidth is the width of the list of conversations, with its border.
	panelWidth = 30
	// minWidth is the least width of a terminal that has room for it beside
	// a conversation.  In a narrower one, it's shown while it has the focus,
	// instead.
	minWidth = 72
)

// paneWidth is the width of the conversation.
func (m Model) paneWidth() int {
	if m.width < minWidth {
		return m.width
	}
	return m.width - panelWidth
}

// panelView is the list of conversations, in the given width.
func (m Model) panelView(width int) string {
	inner := width - 1 // for the border
	// Two lines each, after the heading.
	const head = 2
	fit := max((m.height-head)/2, 1)
	current := max(slices.IndexFunc(m.list, func(s Summary) bool { return s.ID == m.convo.id }), 0)
	first := max(0, min(current-fit/2, len(m.list)-fit))
	lines := []string{roleStyle.Render("Conversations"), statusStyle.Render(truncate("tab: list  ctrl+n: new", inner))}
	for i := first; i < min(first+fit, len(m.list)); i++ {
		s := m.list[i]
		title := ansi.Strip(s.Title)
		if title == "" {
			title = "New conversation"
		}
		title = truncate(" "+title, inner)
		style := lipgloss.NewStyle()
		if i == current {
			style = currentStyle
			title = truncate("▸"+strings.TrimPrefix(title, " "), inner)
			if m.focus == focusList {
				style = selectedStyle
			}
		}
		detail := "   " + s.Model.Model
		if s.NeedsApproval {
			detail = "   needs approval"
		} else if s.Pumping {
			detail = "   generating…"
		}
		lines = append(lines, style.Render(title), statusStyle.Render(truncate(detail, inner)))
	}
	return panelStyle.Width(width).Height(m.height).MaxHeight(m.height).Render(strings.Join(lines, "\n"))
}

func (m Model) View() tea.View {
	var v tea.View
	v.AltScreen = true                    // use the full size of the terminal in its "alternate screen buffer"
	v.MouseMode = tea.MouseModeCellMotion // turn on mouse support so we can track the mouse wheel
	if !m.ready {
		v.SetContent("\n  Initializing...")
		return v
	}

	if m.width < minWidth && m.focus == focusList {
		v.SetContent(m.panelView(m.width))
		return v
	}
	pane, bottom := m.pane()
	content := lipgloss.JoinVertical(lipgloss.Left, strings.TrimSuffix(pane.View(), "\n"), bottom)
	if m.width >= minWidth {
		content = lipgloss.JoinHorizontal(lipgloss.Top, m.panelView(panelWidth), content)
	}
	v.SetContent(content)
	return v
}

// pane is the conversation, and bottom what's below it.
func (m Model) pane() (pane MessagePaneModel, bottom string) {
	below := []string{m.statusLine(), m.textInput.View()}
	if m.focus == focusSystem {
		below = []string{
			statusStyle.Render(truncate("system prompt: esc when done", m.paneWidth())),
			m.systemEditor.View(),
		}
	}
	bottom = lipgloss.JoinVertical(lipgloss.Left, below...)
	return MessagePaneModel{
		Width:  m.paneWidth(),
		Height: max(m.height-lipgloss.Height(bottom), 1),
		Cards:  m.cards,
		Scroll: m.scroll,
	}, bottom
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

// statusLine is statusView, with how full the context is at the right.
func (m Model) statusLine() string {
	width := m.paneWidth()
	meter := contextMeter(m.snap.Context, width >= 60)
	first, rest, more := strings.Cut(m.statusView(max(width-lipgloss.Width(meter)-2, 10)), "\n")
	line := first + strings.Repeat(" ", max(width-lipgloss.Width(first)-lipgloss.Width(meter), 1)) + meter
	if more {
		line += "\n" + rest
	}
	return line
}

// contextMeter shows how full a context is, with a bar if there's room.
func contextMeter(s ContextState, bar bool) string {
	text := shortCount(s.Tokens)
	if s.Estimated {
		text = "~" + text
	}
	limit := s.Limit()
	if limit == 0 {
		return statusStyle.Render(text + " tokens")
	}
	text += "/" + shortCount(limit)
	part := min(float64(s.Tokens)/float64(limit), 1)
	style := statusStyle
	if part >= 0.8 {
		style = warningStyle
	}
	if bar {
		const cells = 10
		n := int(math.Round(part * cells))
		text = strings.Repeat("█", n) + strings.Repeat("░", cells-n) + " " + text
	}
	return style.Render(text)
}

// shortCount writes a number in thousands, if it has any.
func shortCount(n int) string {
	switch {
	case n < 1000:
		return fmt.Sprint(n)
	case n < 99950:
		return fmt.Sprintf("%.1fK", float64(n)/1000)
	}
	return fmt.Sprintf("%.0fK", float64(n)/1000)
}

// statusView says whether a reply is being generated, or what went wrong with
// the last one, in the given width.
func (m Model) statusView(width int) string {
	status := func(s string) string { return statusStyle.Render(truncate(s, width)) }
	switch {
	case m.err != nil:
		return errorStyle.Render(truncate("error: "+m.err.Error(), width))
	case m.notice != "":
		lines := strings.Split(m.notice, "\n")
		for i := range lines {
			lines[i] = status(lines[i])
		}
		return strings.Join(lines[:min(len(lines), max(m.height/2, 1))], "\n")
	case m.snap.Pending != nil:
		return errorStyle.Render(truncate("allow "+m.snap.Pending.Tool+"?  ctrl+y allows it, ctrl+x denies it, esc stops", width))
	case m.snap.Compacting:
		return status("compacting the conversation… (esc to stop)")
	case m.snap.Loading:
		return status("waiting for the model… (esc to stop)")
	case m.snap.Pumping:
		return status("generating… (esc to stop)")
	case m.snap.SaveErr != nil:
		return errorStyle.Render(truncate("this conversation isn't being saved: "+m.snap.SaveErr.Error(), width))
	case errors.Is(m.snap.Err, context.Canceled):
		return status("stopped")
	case m.snap.Err != nil:
		return errorStyle.Render(truncate("error: "+m.snap.Err.Error(), width))
	case m.snap.CompactErr != nil:
		return status(m.snap.CompactErr.Error())
	case len(m.pending) > 0:
		names := make([]string, len(m.pending))
		for i, a := range m.pending {
			names[i] = a.String()
		}
		return status("with the next message: " + strings.Join(names, ", ") + " (/clear to unsend)")
	}
	return status(m.snap.Model.String())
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

	// Scroll is how many lines are hidden below the pane.
	Scroll int
}

// lines are all the cards' lines.
func (m MessagePaneModel) lines() []string {
	var lines []string
	for _, card := range m.Cards {
		for line := range strings.Lines(card.View(m.Width)) {
			lines = append(lines, line)
		}
	}
	return lines
}

func (m MessagePaneModel) View() string {
	wantMessageLines := m.Height
	renderedLines := m.lines()
	if most := max(len(renderedLines)-wantMessageLines, 0); m.Scroll > 0 {
		renderedLines = renderedLines[:len(renderedLines)-min(m.Scroll, most)]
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
	// Approval is about the approval of an action, if there was one.
	Approval string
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
	if m.Approval != "" {
		sections = append(sections, statusStyle.Render(fill(m.Approval)))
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
