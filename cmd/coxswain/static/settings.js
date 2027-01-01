// A conversation's model and system prompt.

import {listModels, setModel, setSystem} from './api.js';

const e = React.createElement;
const {useEffect, useRef, useState} = React;

const BACKENDS = {local: 'This machine (local)', ollama: 'Ollama server'};

const ModelForm = ({id, model, onDone}) => {
  const [backend, setBackend] = useState(model.backend);
  const [name, setName] = useState(model.model);
  const [available, setAvailable] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const dialog = useRef(null);
  useEffect(() => {
    dialog.current.showModal();
    listModels().then(setAvailable, () => setAvailable([]));
  }, []);
  const submit = async ev => {
    ev.preventDefault();
    setBusy(true);
    setError('');
    try {
      await setModel(id, {backend, model: name});
      onDone();
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  };
  const choices = (available || []).filter(choice => choice.backend === backend);
  return e('dialog', {ref: dialog, 'aria-labelledby': 'model-title', onClose: onDone,
                      // Esc closes this, and shouldn't stop a reply too.
                      onKeyDown: ev => ev.stopPropagation()},
           e('form', {onSubmit: submit},
             e('h2', {id: 'model-title'}, 'Model for this conversation'),
             e('label', {}, 'Runs on',
               e('select', {value: backend, onChange: ev => setBackend(ev.target.value)},
                 Object.entries(BACKENDS).map(([value, label]) => e('option', {key: value, value}, label)))),
             e('fieldset', {},
               e('legend', {}, 'Installed'),
               available === null ? e('p', {}, 'Looking…') :
                 choices.length === 0 ? e('p', {}, 'None found.') :
                   choices.map(choice =>
                     e('label', {key: choice.model, className: 'choice'},
                       e('input', {type: 'radio', name: 'model', checked: name === choice.model,
                                   onChange: () => setName(choice.model)}), choice.model))),
             e('label', {}, 'Identifier',
               e('input', {value: name, onChange: ev => setName(ev.target.value), spellCheck: false, autoCapitalize: 'off'}),
               e('small', {}, backend === 'local' ?
                 'hf: and a Hugging Face model, such as hf:Qwen/Qwen3-4B, or ollama: and one in Ollama’s store, such as ollama:gemma4:12b.' :
                 'The model’s name on the server, such as gemma4:12b.')),
             error ? e('p', {className: 'error', role: 'alert'}, error) : null,
             e('div', {className: 'buttons'},
               e('button', {type: 'button', onClick: () => dialog.current.close()}, 'Cancel'),
               e('button', {type: 'submit', className: 'primary', disabled: busy || name.trim() === ''}, busy ? 'Checking…' : 'Use this model'))));
};

export const ModelButton = ({id, model, disabled}) => {
  const [open, setOpen] = useState(false);
  return e(React.Fragment, {},
           e('button', {type: 'button', className: 'model', disabled,
                        title: disabled ? 'The model can’t be changed now' : 'Change the model',
                        onClick: () => setOpen(true)},
             model.model, e('small', {}, model.backend === 'ollama' ? ' on Ollama' : ' local')),
           open ? e(ModelForm, {id, model, onDone: () => setOpen(false)}) : null);
};

// SystemPrompt is the conversation's first message.  It can be edited until
// there are others.
export const SystemPrompt = ({id, text, editable, onError}) => {
  const [draft, setDraft] = useState(text);
  const box = useRef(null);
  // Another page may have changed it.
  useEffect(() => {
    if (document.activeElement !== box.current) {
      setDraft(text);
    }
  }, [text]);
  const save = () => {
    if (draft !== text) {
      setSystem(id, draft).catch(err => { setDraft(text); onError(`Couldn't change the system prompt: ${err.message}`); });
    }
  };
  return e('details', {className: 'message system'},
           e('summary', {}, 'System prompt',
             e('span', {className: 'detail'}, editable ? ' (you can edit it until the first message)' : '')),
           editable ?
             e('textarea', {ref: box, value: draft, rows: 8, 'aria-label': 'System prompt',
                            onChange: ev => setDraft(ev.target.value), onBlur: save}) :
             e('div', {className: 'text'}, text.trim() || '(None)'));
};

// Tools are what the model is given along with the system prompt.  Its chat
// template writes them, in the form that the model was trained with.
export const Tools = ({tools, known}) =>
  e('details', {className: 'message system'},
    e('summary', {}, 'Tools',
      e('span', {className: 'detail'}, tools.length === 0 ? ' (none: this model can’t call them)' :
        ` (${tools.map(tool => tool.name).join(', ')}${known ? '' : ', if this model can call them'})`)),
    e('p', {className: 'detail'}, 'The model is given these after the system prompt, in its own format.'),
    tools.map(({name, description, parameters}) =>
      e('section', {key: name, className: 'tool'},
        e('h3', {}, name),
        e('div', {className: 'text'}, description),
        e('h4', {}, 'Arguments (JSON Schema)'),
        e('pre', {}, parameters))));
