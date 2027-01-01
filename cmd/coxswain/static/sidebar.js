// The list of conversations.

const e = React.createElement;

const when = updated => {
  const date = new Date(updated);
  return date.toDateString() === new Date().toDateString() ?
    date.toLocaleTimeString([], {hour: 'numeric', minute: '2-digit'}) :
    date.toLocaleDateString([], {month: 'short', day: 'numeric', year: 'numeric'});
};

export const Sidebar = ({list, current, open, onNew, onClose}) =>
  e('nav', {className: open ? 'sidebar open' : 'sidebar', 'aria-label': 'Conversations'},
    e('div', {className: 'sidebar-head'},
      e('h1', {}, 'Coxswain'),
      e('button', {type: 'button', onClick: onNew}, 'New')),
    e('ul', {}, list.map(({id, title, model, updated, generating, needsApproval}) =>
      e('li', {key: id},
        // The page shows the conversation that its URL names.
        e('a', {href: `#${id}`, 'aria-current': id === current ? 'page' : undefined, title: title || undefined, onClick: onClose},
          e('span', {className: 'title'}, title || 'New conversation'),
          e('span', {className: 'detail'}, needsApproval ? e('strong', {className: 'escalate'}, 'Needs approval') : generating ? 'Generating…' : when(updated), ' · ', model))))));
