package main

import (
	"cmp"
	"context"
	"encoding/json/v2"
	"fmt"
	"io"
	"net/http"
	"strings"
)

type HTTPToolInput struct {
	Method        string `json:"method,omitempty" jsonschema:"the HTTP method; GET if it's left out"`
	URL           string `json:"url" jsonschema:"the URL to make the request to"`
	TextBody      string `json:"textBody,omitempty" jsonschema:"the request's body"`
	Justification string `json:"justification" jsonschema:"one sentence on how this serves the user's request"`
}

type HTTPToolOutput struct {
	Status   string `json:"status,omitempty"`
	MIMEType string `json:"mimeType,omitempty"`
	TextBody string `json:"textBody,omitempty"`
}

// HTTPTool makes HTTP requests.  They have to be approved, even to read, since
// a URL can carry what the model has read elsewhere.
type HTTPTool struct {
}

var _ ReviewedTool = (*HTTPTool)(nil)

const HTTPToolDescription = `Make an HTTP request.

The user may be asked to approve it.  The result is a JSON object:
* status: The HTTP status from the server.
* mimeType: The MIME type of the response.
* textBody: The response's body.  If it isn't text, this may be mangled.
`

func (t *HTTPTool) Describe() *ToolDescription {
	return &ToolDescription{
		Name:         "httprequest",
		Description:  HTTPToolDescription,
		InputSchema:  schemaFor[HTTPToolInput](),
		OutputSchema: schemaFor[HTTPToolOutput](),
	}
}

func (t *HTTPTool) Review(env ToolEnv, input []byte) (Action, error) {
	in, err := parseInput[HTTPToolInput](input)
	if err != nil {
		return Action{}, err
	}
	if _, err := http.NewRequest(in.Method, in.URL, nil); err != nil {
		return Action{}, err
	}
	detail := cmp.Or(in.Method, http.MethodGet) + " " + in.URL
	if in.TextBody != "" {
		detail += "\n\n" + in.TextBody
	}
	return Action{Detail: detail, Justification: in.Justification}, nil
}

func (t *HTTPTool) Call(ctx context.Context, env ToolEnv, input []byte) (ToolResult, error) {
	in, err := parseInput[HTTPToolInput](input)
	if err != nil {
		return ToolResult{}, err
	}
	req, err := http.NewRequestWithContext(ctx, in.Method, in.URL, strings.NewReader(in.TextBody))
	if err != nil {
		return ToolResult{}, err
	}
	req.Header.Set("User-Agent", "CoxswainBot/0.0 (https://row-major.net/)")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return ToolResult{}, err
	}
	defer resp.Body.Close()

	body := &clippedBuffer{}
	if _, err := io.Copy(body, resp.Body); err != nil {
		return ToolResult{}, fmt.Errorf("while reading the response's body: %w", err)
	}
	out, err := json.Marshal(&HTTPToolOutput{
		Status:   resp.Status,
		MIMEType: resp.Header.Get("Content-Type"),
		TextBody: body.String(),
	})
	if err != nil {
		return ToolResult{}, err
	}
	return ToolResult{Text: string(out)}, nil
}
