// The page: the conversation, and a box to add to it.

import {send, stop, useConversation} from './api.js';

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

const Message = ({message, queued, live}) => {
  const {role, thinking, content, images, toolCalls, toolName} = message;
  const empty = !thinking && !content && toolCalls.length === 0 && images.length === 0;
  return e('article', {className: `message ${role}${queued ? ' queued' : ''}`},
           e('h2', {}, toolName ? `${role}: ${toolName}` : role, queued ? ' (waiting for the reply)' : null),
           images.length === 0 ? null :
             e('div', {className: 'images'}, images.map((id, i) =>
               e('a', {key: i, href: `api/images/${id}`, target: '_blank', rel: 'noreferrer'},
                 e('img', {src: `api/images/${id}`, alt: 'Attached image'})))),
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

const Conversation = ({state}) => {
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
  }, [state.messages, state.queued]);
  return e('main', {ref: pane, onScroll, tabIndex: 0, 'aria-label': 'Conversation'},
           count === 0 ? e('p', {className: 'hint'}, 'Send a message to start.') : null,
           state.messages.map((message, i) =>
             e(MessageCard, {key: i, message, live: state.generating && i === state.messages.length - 1})),
           state.queued.map((message, i) => e(MessageCard, {key: `queued-${i}`, message, queued: true})));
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

const Status = ({state, sendError}) => {
  if (!state.connected) {
    return e('p', {className: 'status error', role: 'status'}, 'Not connected to the server. Trying again…');
  }
  if (sendError) {
    return e('p', {className: 'status error', role: 'alert'}, `Couldn't send: ${sendError}`);
  }
  if (state.generating) {
    return e('p', {className: 'status', role: 'status'}, 'Generating… (Esc to stop)');
  }
  if (state.error) {
    return e('p', {className: 'status error', role: 'alert'}, `Error: ${state.error}`);
  }
  return e('p', {className: 'status', role: 'status'}, state.stopped ? 'Stopped' : '');
};

const Composer = ({state, files, setFiles, addFiles, onError}) => {
  const [text, setText] = useState('');
  const [sending, setSending] = useState(false);
  const box = useRef(null);
  const picker = useRef(null);

  // Grow with the text, up to the limit in the style sheet.
  useLayoutEffect(() => {
    box.current.style.height = 'auto';
    box.current.style.height = `${box.current.scrollHeight + 2}px`;
  }, [text]);

  const canSend = state.connected && !sending && text.trim() !== '';
  const submit = async () => {
    if (!canSend) {
      return;
    }
    setSending(true);
    onError('');
    try {
      await send(text, files);
      setText('');
      setFiles([]);
    } catch (err) {
      onError(err.message);
    } finally {
      setSending(false);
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
             state.vision ? e(React.Fragment, {},
               e('input', {ref: picker, type: 'file', accept: 'image/png,image/jpeg,image/gif', multiple: true, hidden: true,
                           onChange: ev => { addFiles([...ev.target.files]); ev.target.value = ''; }}),
               e('button', {type: 'button', title: 'Attach images, or paste or drop them',
                            onClick: () => picker.current.click()}, 'Image')) : null,
             e('textarea', {ref: box, value: text, rows: 1, autoFocus: true, readOnly: sending,
                            placeholder: 'Message', 'aria-label': 'Message',
                            title: 'Enter sends, Shift+Enter starts a new line',
                            onChange: ev => setText(ev.target.value), onKeyDown, onPaste}),
             state.generating ? e('button', {type: 'button', onClick: () => stop().catch(err => onError(err.message))}, 'Stop') : null,
             e('button', {type: 'submit', className: 'primary', disabled: !canSend}, 'Send')));
};

const App = () => {
  const state = useConversation();
  const [files, setFiles] = useState([]);
  const [sendError, setSendError] = useState('');

  useEffect(() => {
    document.title = state.model ? `${state.model} – Coxswain` : 'Coxswain';
  }, [state.model]);

  useEffect(() => {
    if (!state.generating) {
      return undefined;
    }
    const onKeyDown = ev => {
      if (ev.key === 'Escape' && !ev.isComposing) {
        stop().catch(err => setSendError(err.message));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [state.generating]);

  const addFiles = added => {
    if (!state.vision) {
      setSendError("the model can't see images");
      return;
    }
    const images = added.filter(file => file.type.startsWith('image/'));
    setSendError(images.length < added.length ? 'only images can be attached' : '');
    setFiles(files => [...files, ...images]);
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
           e('header', {}, e('h1', {}, 'Coxswain'), e('span', {}, state.model)),
           e(Conversation, {state}),
           e('footer', {},
             e(Status, {state, sendError}),
             e(Composer, {state, files, setFiles, addFiles, onError: setSendError})));
};

ReactDOM.createRoot(document.getElementById('root')).render(e(App));
