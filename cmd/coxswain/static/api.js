// The server's API.  See webui.go.

// Changes are made one at a time, in order, so that one that's made by leaving
// a field, such as the system prompt's, is done before the click that did so
// sends a message.
let last = Promise.resolve();

const change = (method, path, body = {}) => {
  const result = last.then(async () => {
    let response;
    try {
      response = await fetch(path, {
        method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
      });
    } catch {
      throw new Error("can't reach the server");
    }
    if (!response.ok) {
      throw new Error((await response.text()).trim() || response.statusText);
    }
    return response.status === 204 ? undefined : response.json();
  });
  last = result.catch(() => {});
  return result;
};

const base64 = file => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(',') + 1));
  reader.onerror = () => reject(new Error(`can't read ${file.name}`));
  reader.readAsDataURL(file);
});

const path = id => `api/conversations/${encodeURIComponent(id)}`;

// newConversation returns the ID of a new conversation.
export const newConversation = async () => (await change('POST', 'api/conversations')).id;

// send sends a message, with image files.
export const send = async (id, text, files) =>
  change('POST', `${path(id)}/messages`, {text, images: await Promise.all(files.map(base64))});

// stop stops the reply being generated, if there is one.  It doesn't wait for
// other changes.
export const stop = id => fetch(`${path(id)}/stop`, {method: 'POST'});

// decide allows or denies the action that's waiting for approval, if it's still
// the one called approval.
export const decide = (id, approval, allow) => change('POST', `${path(id)}/decision`, {id: approval, allow});

// compact has the model replace the start of the conversation with a summary,
// for itself, which focuses on something if focus isn't ''.
export const compact = (id, focus) => change('POST', `${path(id)}/compact`, {focus});

export const setSystem = (id, text) => change('PUT', `${path(id)}/system`, {text});
export const setModel = (id, model) => change('PUT', `${path(id)}/model`, model);
export const listModels = async () => (await fetch('api/models')).json();
export const imageURL = (id, image) => `${path(id)}/images/${image}`;

// useConversation returns the state of conversation id, or null until it's
// known, its sub-conversations, the list of conversations, and whether the server is connected, all
// kept up to date.  It calls onMissing if there's no such conversation.
export const useConversation = (id, onMissing) => {
  const [conversation, setConversation] = React.useState(null);
  const [list, setList] = React.useState([]);
  const [subs, setSubs] = React.useState({of: '', list: []});
  const [connected, setConnected] = React.useState(false);
  React.useEffect(() => {
    if (!id) {
      return undefined;
    }
    // It reconnects by itself, and then starts with the whole conversation.
    const source = new EventSource(`${path(id)}/events`);
    source.onmessage = ev => {
      const {conversation, list, subs} = JSON.parse(ev.data);
      if (conversation) {
        setConversation(old => {
          const before = old && old.id === id ? old.messages.slice(0, conversation.start) : [];
          return {...conversation, messages: [...before, ...conversation.messages]};
        });
      }
      if (list) {
        setList(list);
      }
      if (subs) {
        setSubs({of: id, list: subs});
      }
      setConnected(true);
    };
    source.onerror = () => {
      setConnected(false);
      // It only gives up if the server answers, but not with events.
      if (source.readyState === EventSource.CLOSED) {
        onMissing(id);
      }
    };
    return () => source.close();
  }, [id]);
  return {
    conversation: conversation && conversation.id === id ? conversation : null,
    subs: subs.of === id ? subs.list : [], list, connected,
  };
};
