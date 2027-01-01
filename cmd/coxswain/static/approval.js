// Actions that need the user's approval, and how that went.

import {decide} from './api.js';

const e = React.createElement;
const {useState} = React;

// Detail is all of an action.  A change to a file is a unified diff.
const Detail = ({text}) => {
  const isDiff = /^--- .*\n\+\+\+ /.test(text);
  return e('pre', {className: 'action', tabIndex: 0, 'aria-label': 'What it would do'}, !isDiff ? text :
    text.split('\n').map((line, i) =>
      e('span', {key: i, className: i < 2 ? 'file' : {'+': 'added', '-': 'removed', '@': 'hunk'}[line[0]]}, line + '\n')));
};

const Review = ({approval: {reviewing, verdict, reason}}) => {
  if (reviewing) {
    return e('p', {className: 'review'}, 'The model is reviewing this…');
  }
  if (!verdict) {
    return e('p', {className: 'review'}, 'Decided before the review was finished.');
  }
  return e('p', {className: 'review'}, 'Review: ', e('strong', {className: verdict.toLowerCase()}, verdict), reason ? ` – ${reason}` : null);
};

const Justification = ({text}) => text ? e('p', {}, e('span', {className: 'detail'}, 'The model says: '), text) : null;

const Facts = ({facts}) => (facts || []).map((fact, i) => e('p', {key: i, className: 'fact'}, `⚠ ${fact}`));

// PendingApproval asks the user about an action.
export const PendingApproval = ({id, approval, onError}) => {
  const [sent, setSent] = useState(false);
  const answer = async allow => {
    setSent(true);
    try {
      await decide(id, approval.id, allow);
    } catch (err) {
      setSent(false);
      onError(`Couldn't answer: ${err.message}`);
    }
  };
  return e('section', {className: 'approval', 'aria-labelledby': 'approval-title'},
           e('h2', {id: 'approval-title'}, `Allow ${approval.tool}?`),
           e(Justification, {text: approval.justification}),
           e(Detail, {text: approval.detail}),
           e(Facts, {facts: approval.facts}),
           e(Review, {approval}),
           e('div', {className: 'buttons'},
             e('button', {type: 'button', disabled: sent, onClick: () => answer(false)}, 'Deny'),
             e('button', {type: 'button', className: 'primary', disabled: sent, onClick: () => answer(true)}, 'Allow')));
};

// PastApproval says how the approval of a tool's call went.
export const PastApproval = ({approval}) =>
  e('details', {className: 'past-approval'},
    e('summary', {}, {allowed: 'You allowed this', denied: 'You denied this'}[approval.decision] || 'Stopped before you decided',
      approval.verdict ? e(React.Fragment, {}, '. Review: ', e('strong', {className: approval.verdict.toLowerCase()}, approval.verdict)) : null),
    e(Justification, {text: approval.justification}),
    e(Detail, {text: approval.detail}),
    e(Facts, {facts: approval.facts}),
    e(Review, {approval}));
