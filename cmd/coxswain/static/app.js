// The page: a list of conversations, and one of them, with a box to add to it.

import {imageURL, newConversation, send, stop, useConversation} from './api.js';
import {PastApproval, PendingApproval} from './approval.js';
import {Compacted, ContextMeter} from './context.js';
import {ModelButton, SystemPrompt, Tools} from './settings.js';
import {Sidebar} from './sidebar.js';

const e = React.createElement;
const {useEffect, useLayoutEffect, useRef, useState} = React;

// The most lines of a tool's result that are shown before it's opened.
const MAX_TOOL_LINES = 8;

const ToolResult = ({content}) => {
  const lines = content.trimEnd().split('\n');
  // Results are often one long line.
  const long = lines.length > MAX_TOOL_LINES || content.length > 800;
  if (!long) {
    return e('pre', {className: 'tool-result'}, content);
  }
  const preview = lines.slice(0, MAX_TOOL_LINES).join('\n').slice(0, 800);
  return e('details', {className: 'tool-result'},
           e('summary', {}, e('pre', {}, preview + '…'),
             e('span', {className: 'more'}, `Show all ${content.length.toLocaleString()} characters`)),
           e('pre', {}, content));
};

const Message = ({id, message, queued, live}) => {
  const {role, thinking, content, images, toolCalls, toolName, approval} = message;
  const empty = !thinking && !content && toolCalls.length === 0 && images.length === 0;
  return e('article', {className: `message ${role}${queued ? ' queued' : ''}`},
           e('h2', {}, toolName ? `${role}: ${toolName}` : role, queued ? ' (waiting for the reply)' : null),
           approval ? e(PastApproval, {approval}) : null,
           images.length === 0 ? null :
             e('div', {className: 'images'}, images.map((image, i) =>
               e('a', {key: i, href: imageURL(id, image), target: '_blank', rel: 'noreferrer'},
                 e('img', {src: imageURL(id, image), alt: 'Attached image'})))),
           thinking ? e('details', {className: 'thinking', open: true},
                        e('summary', {}, 'Thinking'), e('div', {className: 'text'}, thinking.trim())) : null,
           role === 'tool' ? e(ToolResult, {content}) :
             content ? e('div', {className: 'text'}, content.trim()) : null,
           toolCalls.map((call, i) =>
             e('pre', {key: i, className: 'tool-call'}, `→ ${call.name} ${call.arguments}`)),
           live && empty ? e('div', {className: 'waiting'}, '…') : null);
};

// Settled messages are the same objects from one change to the next, so they
// needn't be rendered again for each token.
const MessageCard = React.memo(Message);

// SubConversations are those that the harness had with a model for this one.
const SubConversations = ({subs}) => subs.length === 0 ? null :
  e('details', {className: 'message system'},
    e('summary', {}, 'Sub-conversations', e('span', {className: 'detail'}, ` (${subs.length})`)),
    e('ul', {}, subs.map(({id, purpose, generating}) =>
      e('li', {key: id}, e('a', {href: `#${id}`}, purpose), generating ? ' (running)' : null))));

const Conversation = ({state, subs, onError}) => {
  const pane = useRef(null);
  // Follow the end of the conversation, unless the user has scrolled up.
  const follow = useRef(true);
  const onScroll = () => {
    const {scrollHeight, scrollTop, clientHeight} = pane.current;
    follow.current = scrollHeight - scrollTop - clientHeight < 40;
  };
  const count = state.messages.length + state.queued.length;
  const lastCount = useRef(0);
  useLayoutEffect(() => {
    // A message of the user's own brings them back to the end.
    const last = state.queued.at(-1) || state.messages.at(count - 1);
    if (count > lastCount.current && last && last.role === 'user') {
      follow.current = true;
    }
    lastCount.current = count;
    if (follow.current) {
      pane.current.scrollTop = pane.current.scrollHeight;
    }
  }, [state.messages, state.queued, state.pending]);
  return e('main', {ref: pane, onScroll, tabIndex: 0, 'aria-label': 'Conversation'},
           e(SystemPrompt, {id: state.id, text: state.system, editable: !state.started && !state.parent, onError}),
           state.parent ? null : e(Tools, {tools: state.tools, known: state.toolsKnown}),
           e(SubConversations, {subs}),
           count === 0 ? e('p', {className: 'hint'}, 'Send a message to start.') : null,
           state.messages.map((message, i) =>
             e(React.Fragment, {key: i},
               state.compactions.map((compaction, j) => compaction.until === i ?
                 e(Compacted, {key: j, compaction, current: j === state.compactions.length - 1}) : null),
               e(MessageCard, {id: state.id, message, live: state.generating && !state.compacting && i === state.messages.length - 1}))),
           state.pending ? e(PendingApproval, {key: state.pending.id, id: state.id, approval: state.pending, onError}) : null,
           state.queued.map((message, i) => e(MessageCard, {key: `queued-${i}`, id: state.id, message, queued: true})));
};

const Attachment = ({file, onRemove}) => {
  const [url, setURL] = useState('');
  useEffect(() => {
    const url = URL.createObjectURL(file);
    setURL(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  return e('li', {},
           url ? e('img', {src: url, alt: file.name}) : null,
           e('button', {type: 'button', 'aria-label': `Remove ${file.name}`, title: 'Remove', onClick: onRemove}, '✕'));
};

const Status = ({state, connected, problem}) => {
  const error = text => e('p', {className: 'status error', role: 'alert'}, text);
  if (!connected) {
    return error('Not connected to the server. Trying again…');
  }
  if (problem) {
    return error(problem);
  }
  if (state.saveError) {
    return error(`This conversation isn't being saved: ${state.saveError}`);
  }
  if (state.error) {
    return error(`Error: ${state.error}`);
  }
  if (state.compactError && !state.generating) {
    return e('p', {className: 'status', role: 'status'}, state.compactError);
  }
  const text = state.compacting ? 'Compacting the conversation… (Esc to stop)' : state.pending ? 'Waiting for you to allow or deny this. (Esc to stop)' : state.loading ? 'Waiting for the model… (Esc to stop)' :
    state.generating ? 'Generating… (Esc to stop)' : state.stopped ? 'Stopped' : '';
  return e('p', {className: 'status', role: 'status'}, text);
};

const Composer = ({state, connected, draft, setDraft, addFiles, onError}) => {
  const {text, files} = draft;
  const setText = text => setDraft(draft => ({...draft, text}));
  const setFiles = files => setDraft(draft => ({...draft, files}));
  const [sending, setSending] = useState(false);
  const box = useRef(null);
  const picker = useRef(null);

  // Grow with the text, up to the limit in the style sheet.
  useLayoutEffect(() => {
    box.current.style.height = 'auto';
    box.current.style.height = `${box.current.scrollHeight + 2}px`;
  }, [text]);

  const canSend = connected && !sending && text.trim() !== '';
  const submit = async () => {
    if (!canSend) {
      return;
    }
    setSending(true);
    onError('');
    try {
      await send(state.id, text, files);
      setDraft(() => NO_DRAFT);
    } catch (err) {
      onError(`Couldn't send: ${err.message}`);
    }
    setSending(false);
    // The user may have gone to another conversation.
    if (box.current) {
      box.current.focus();
    }
  };
  const onKeyDown = ev => {
    // Enter also picks a word in an input method, such as for Japanese.
    if (ev.key === 'Enter' && !ev.shiftKey && !ev.nativeEvent.isComposing) {
      ev.preventDefault();
      submit();
    }
  };
  const onPaste = ev => {
    if (ev.clipboardData.files.length > 0) {
      ev.preventDefault();
      addFiles([...ev.clipboardData.files]);
    }
  };
  return e('form', {onSubmit: ev => { ev.preventDefault(); submit(); }},
           files.length === 0 ? null :
             e('ul', {className: 'attachments', 'aria-label': 'Images to send'}, files.map((file, i) =>
               e(Attachment, {key: `${i}-${file.name}-${file.size}`, file,
                              onRemove: () => setFiles(files.filter((_, j) => j !== i))}))),
           e('div', {className: 'row'},
             state.blindModel ? null : e(React.Fragment, {},
               e('input', {ref: picker, type: 'file', accept: 'image/png,image/jpeg,image/gif', multiple: true, hidden: true,
                           onChange: ev => { addFiles([...ev.target.files]); ev.target.value = ''; }}),
               e('button', {type: 'button', title: 'Attach images, or paste or drop them',
                            onClick: () => picker.current.click()}, 'Image')),
             e('textarea', {ref: box, value: text, rows: 1, autoFocus: true, readOnly: sending,
                            placeholder: 'Message', 'aria-label': 'Message',
                            title: 'Enter sends, Shift+Enter starts a new line',
                            onChange: ev => setText(ev.target.value), onKeyDown, onPaste}),
             state.generating ? e('button', {type: 'button', onClick: () => stop(state.id)}, 'Stop') : null,
             e('button', {type: 'submit', className: 'primary', disabled: !canSend}, 'Send')));
};

const NO_DRAFT = {text: '', files: []};

// useFragment returns the URL's fragment: the conversation's ID, or ''.
const useFragment = () => {
  const [fragment, setFragment] = useState(location.hash.slice(1));
  useEffect(() => {
    const onChange = () => setFragment(location.hash.slice(1));
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return fragment;
};

const App = () => {
  const id = useFragment();
  const [problem, setProblem] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  // What's been written but not sent, by conversation.
  const [drafts, setDrafts] = useState({});

  const startNew = async replace => {
    try {
      const fragment = `#${await newConversation()}`;
      if (replace === true) {
        // Going back shouldn't come to a page without a conversation.
        location.replace(fragment);
      } else {
        location.hash = fragment;
      }
      setSidebarOpen(false);
    } catch (err) {
      setProblem(`Couldn't start a conversation: ${err.message}`);
    }
  };
  const {conversation: state, subs, list, connected} = useConversation(id, () => startNew(true));
  useEffect(() => {
    setProblem('');
    if (!id) {
      startNew(true);
    }
  }, [id]);

  const title = (list.find(item => item.id === id) || {}).title;
  useEffect(() => {
    document.title = title ? `${title} – Coxswain` : 'Coxswain';
  }, [title]);

  const generating = Boolean(state) && state.generating;
  useEffect(() => {
    if (!generating) {
      return undefined;
    }
    const onKeyDown = ev => {
      if (ev.key === 'Escape' && !ev.isComposing) {
        stop(id);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [id, generating]);

  const setDraft = update => setDrafts(drafts => ({...drafts, [id]: update(drafts[id] || NO_DRAFT)}));
  const addFiles = added => {
    if (!state || state.blindModel) {
      setProblem("The model can't see images");
      return;
    }
    const images = added.filter(file => file.type.startsWith('image/'));
    setProblem(images.length < added.length ? 'Only images can be attached' : '');
    setDraft(draft => ({...draft, files: [...draft.files, ...images]}));
  };
  const onDrop = ev => {
    if (ev.dataTransfer.files.length > 0) {
      ev.preventDefault();
      addFiles([...ev.dataTransfer.files]);
    }
  };
  // Without this, the browser opens a dropped file instead.
  const onDragOver = ev => {
    if (ev.dataTransfer.types.includes('Files')) {
      ev.preventDefault();
    }
  };
  return e('div', {className: 'app', onDrop, onDragOver},
           e(Sidebar, {list, current: (state && state.parent) || id, open: sidebarOpen, onNew: startNew, onClose: () => setSidebarOpen(false)}),
           e('div', {className: 'conversation'},
             e('header', {},
               e('button', {type: 'button', className: 'menu', 'aria-expanded': sidebarOpen,
                            onClick: () => setSidebarOpen(open => !open)}, 'Conversations'),
               state ? e(ModelButton, {key: id, id, model: state.model, disabled: state.generating || Boolean(state.parent)}) : null,
               state ? e(ContextMeter, {key: `context-${id}`, id, context: state.context, compacting: state.compacting, readOnly: Boolean(state.parent), onError: setProblem}) : null,
               state ? e('span', {className: 'scratch', title: 'The current directory of its tools, for temporary files'}, state.scratchDir) : null),
             // Keyed by conversation, so that nothing of one is left in the next.
             state ? e(Conversation, {key: id, state, subs, onError: setProblem}) : e('main', {}),
             e('footer', {},
               state || problem || !connected ? e(Status, {state: state || {}, connected: connected || !id, problem}) : null,
               state && state.parent ?
                 e('p', {className: 'sub-note'}, `This is a sub-conversation (${state.purpose}), which can only be read. `,
                   e('a', {href: `#${state.parent}`}, 'Go back')) : null,
               state && !state.parent ? e(Composer, {key: id, state, connected, draft: drafts[id] || NO_DRAFT, setDraft, addFiles, onError: setProblem}) : null)));
};

ReactDOM.createRoot(document.getElementById('root')).render(e(App));
