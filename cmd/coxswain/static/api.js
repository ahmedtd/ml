// The server's API.  See webui.go.

const initialState = {
  connected: false, model: '', vision: false, messages: [], queued: [], generating: false, stopped: false, error: '',
};

const applyEvent = (state, {start, messages, ...rest}) =>
  ({...rest, connected: true, messages: [...state.messages.slice(0, start), ...messages]});

// useConversation returns the conversation's state, kept up to date.
export const useConversation = () => {
  const [state, setState] = React.useState(initialState);
  React.useEffect(() => {
    // It reconnects by itself, and then starts with the whole conversation.
    const source = new EventSource('api/events');
    source.onmessage = ev => {
      const change = JSON.parse(ev.data);
      setState(state => applyEvent(state, change));
    };
    source.onerror = () => setState(state => ({...state, connected: false}));
    return () => source.close();
  }, []);
  return state;
};

const post = async (path, body) => {
  let response;
  try {
    response = await fetch(path, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
  } catch {
    throw new Error("can't reach the server");
  }
  if (!response.ok) {
    throw new Error((await response.text()).trim() || response.statusText);
  }
};

const base64 = file => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(',') + 1));
  reader.onerror = () => reject(new Error(`can't read ${file.name}`));
  reader.readAsDataURL(file);
});

// send sends a message, with image files.
export const send = async (text, files) => post('api/messages', {text, images: await Promise.all(files.map(base64))});

// stop stops the reply being generated, if there is one.
export const stop = () => post('api/stop', {});
