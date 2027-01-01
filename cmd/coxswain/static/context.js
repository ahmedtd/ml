// How full the model's context is, and where the conversation was compacted.

import {compact} from './api.js';

const e = React.createElement;
const {useEffect, useRef, useState} = React;

const count = n => n.toLocaleString();
// short writes a number in thousands, if it has any.
const short = n => n < 1000 ? `${n}` : `${(n / 1000).toFixed(n < 99950 ? 1 : 0)}K`;
const seconds = s => s < 10 ? `${s.toFixed(1)} s` : `${Math.round(s)} s`;

export const ContextMeter = ({id, context, compacting, readOnly, onError}) => {
  const {tokens, estimated, max, compactAt, last} = context;
  const limit = compactAt || max;
  const part = limit ? Math.min(tokens / limit, 1) : 0;
  const [open, setOpen] = useState(false);
  const [focus, setFocus] = useState('');
  const box = useRef(null);
  useEffect(() => {
    if (!open) {
      return undefined;
    }
    const onPointerDown = ev => {
      if (!box.current.contains(ev.target)) {
        setOpen(false);
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [open]);
  const onCompact = async ev => {
    ev.preventDefault();
    setOpen(false);
    onError('');
    try {
      await compact(id, focus);
      setFocus('');
    } catch (err) {
      onError(`Couldn't compact: ${err.message}`);
    }
  };
  const row = (name, value) => e(React.Fragment, {key: name}, e('dt', {}, name), e('dd', {}, value));
  const text = `${estimated ? '~' : ''}${short(tokens)}${limit ? ` / ${short(limit)}` : ''}`;
  return e('div', {className: 'context', ref: box},
           e('button', {type: 'button', 'aria-expanded': open, title: 'How much of the model\'s context this conversation uses',
                        'aria-label': `Context: ${text} tokens`, onClick: () => setOpen(!open)},
             limit ? e('span', {className: `bar${part >= 0.8 ? ' high' : ''}${compacting ? ' busy' : ''}`, 'aria-hidden': true},
                       e('span', {style: {width: `${100 * part}%`}})) : null,
             text),
           open ? e('div', {className: 'context-details'},
             e('dl', {},
               row('In the context', `${estimated ? 'about ' : ''}${count(tokens)} tokens`),
               row('Compacted at', compactAt ? `${count(compactAt)} tokens` : 'never'),
               row('The model\'s limit', max ? `${count(max)} tokens` : 'not known until it\'s loaded'),
               last ? row('Last prompt', `${count(last.promptTokens)} tokens, ${count(last.promptRead)} of them new, read in ${seconds(last.promptSeconds)}`) : null,
               last ? row('Last reply', `${count(last.replyTokens)} tokens in ${seconds(last.replySeconds)}` +
                                        (last.replySeconds > 0 ? ` (${(last.replyTokens / last.replySeconds).toFixed(1)}/s)` : '')) : null),
             readOnly ? null : e('form', {onSubmit: onCompact},
               e('p', {}, 'Compacting has the model summarize the start of the conversation, for itself. You still see all of it.'),
               e('input', {type: 'text', value: focus, placeholder: 'Focus on… (optional)', 'aria-label': 'What the summary should focus on',
                           onChange: ev => setFocus(ev.target.value)}),
               e('button', {type: 'submit', disabled: compacting}, compacting ? 'Compacting…' : 'Compact now'))) : null);
};

// Compacted marks the end of what a summary replaced.
export const Compacted = ({compaction, current}) => e('details', {className: 'compacted'},
  e('summary', {}, `Compacted here: about ${short(compaction.before)} → ${short(compaction.after)} tokens`),
  e('p', {}, current ? 'Of what\'s above, the model now has your messages, and this summary that it wrote:' :
    'This summary was replaced by a later one.'),
  e('div', {className: 'text'}, compaction.summary));
