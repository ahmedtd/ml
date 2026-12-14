package main

// A simple program demonstrating the text input component from the Bubbles
// component library.

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"strings"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/google/subcommands"
	"github.com/muesli/reflow/wordwrap"
	olapi "github.com/ollama/ollama/api"
)

type TUICommand struct {
	model string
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
	f.StringVar(&c.model, "model", "gemma4:12b", "Ollama model name from the registry")
}

func (c *TUICommand) Execute(ctx context.Context, f *flag.FlagSet, _ ...interface{}) subcommands.ExitStatus {
	if err := c.do(ctx); err != nil {
		log.Printf("Error: %v", err)
		return subcommands.ExitFailure
	}
	return subcommands.ExitSuccess
}

func (c *TUICommand) do(ctx context.Context) error {
	olClient, err := olapi.ClientFromEnvironment()
	if err != nil {
		return fmt.Errorf("while creating Ollama client: %w", err)
	}

	convo := NewConversation(olClient, c.model, []Tool{
		&HTTPTool{},
	})

	mdl := &Model{
		convo: convo,
	}

	p := tea.NewProgram(mdl)
	if _, err := p.Run(); err != nil {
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
			m.convo.AddUserMessage(m.textInput.Value())
			m.textInput.Reset()
			cmds = append(cmds, pumpConvoCmd(m.convo))

		case "ctrl+c", "esc":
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
			m.textInput.CharLimit = 156
			m.textInput.SetWidth(20)

			m.messagePane = MessagePaneModel{
				Width:  msg.Width,
				Height: msg.Height - 2,
			}

			m.ready = true
		}

		m.width = msg.Width
		m.height = msg.Height

		m.messagePane.Height = msg.Height - lipgloss.Height(m.textInput.View()) - 1 // Assume 1 is the height of the input bar
		m.messagePane.Width = msg.Width

		m.textInput.SetWidth(m.width)

	case convoChangeEvt:
		history := m.convo.MessageHistory()
		m.messagePane.Cards = makeMessageCards(history)
		cmds = append(cmds, convoWaitForChangeCmd(m.convo))

	case pumpFinishedMsg:
		m.err = msg.err
	}

	return m, tea.Batch(cmds...)
}

type pumpFinishedMsg struct {
	err error
}

func pumpConvoCmd(convo *Conversation) tea.Cmd {
	return func() tea.Msg {
		ctx := context.Background()
		if err := convo.Pump(ctx, true); err != nil {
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
	boldStyle = lipgloss.NewStyle().Bold(true)
)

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
		m.textInput.View(),
	))

	return v
}

type messageRun struct {
	Role string
	Msgs []olapi.Message
}

func makeMessageCards(msgs []olapi.Message) []MessageCardModel {
	// Group messages into runs of messages with the same role.
	var runs []messageRun
	for _, msg := range msgs {
		switch msg.Role {
		case "assistant", "user", "system": // Can collapse into runs
			if len(runs) == 0 {
				runs = append(runs, messageRun{
					Role: msg.Role,
				})
			}
			if runs[len(runs)-1].Role != msg.Role {
				runs = append(runs, messageRun{
					Role: msg.Role,
				})
			}

			runs[len(runs)-1].Msgs = append(runs[len(runs)-1].Msgs, msg)

			// Tool calls break runs
			if len(msg.ToolCalls) != 0 {
				runs = append(runs, messageRun{
					Role: msg.Role,
				})
			}

		default: // Other roles don't collapse
			runs = append(runs, messageRun{
				Role: msg.Role,
				Msgs: []olapi.Message{msg},
			})
		}
	}

	var cards []MessageCardModel
	for _, run := range runs {
		card := MessageCardModel{
			Role: run.Role,
		}

		// Collapse the content of the run
		buf := &bytes.Buffer{}
		for _, msg := range run.Msgs {
			buf.WriteString(msg.Content)
		}
		card.Content = buf.String()

		// Pick the tool response information (tool responses should be in runs
		// all by themselves).
		for _, msg := range run.Msgs {
			card.ToolResponseID = msg.ToolCallID
			card.ToolResponseName = msg.ToolName
		}

		// Pick all tool call information (tools calls should all be
		// concentrated in the last message of the run).
		for _, msg := range run.Msgs {
			for _, tc := range msg.ToolCalls {
				argJSON, err := json.MarshalIndent(tc.Function.Arguments, "", "  ")
				if err != nil {
					argJSON = []byte("Marshal Error: " + err.Error())
				}

				card.ToolCalls = append(card.ToolCalls, ToolCallModel{
					ID:   tc.ID,
					Name: tc.Function.Name,
					Args: string(argJSON),
				})
			}
		}

		cards = append(cards, card)
	}

	return cards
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

	Content string

	ToolCalls []ToolCallModel

	ToolResponseID   string
	ToolResponseName string
}

func (m MessageCardModel) View(width int) string {
	roleSignifier := m.Role + "> "
	dataStr := lipgloss.JoinVertical(lipgloss.Left, roleSignifier)

	contentStr := wordwrap.String(m.Content, width-lipgloss.Width(dataStr))

	rendered := lipgloss.JoinHorizontal(lipgloss.Top, dataStr, contentStr)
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
