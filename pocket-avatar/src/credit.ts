// The small round i in the corner. The licence asks for a visible credit; this is the easy way to give it.
export const CREDIT = { by: 'Steve Darlow', site: 'https://darlow.me', code: 'https://github.com/kerpopule/pocket-avatar' };
export function credit() {
  const b = Object.assign(document.createElement('button'), {
    type: 'button',
    className: 'i',
    ariaLabel: 'About this avatar',
    ariaExpanded: 'false',
    textContent: 'i',
  });
  const card = Object.assign(document.createElement('div'), { className: 'card', hidden: true });
  const link = (href: string, text: string) =>
    Object.assign(document.createElement('a'), { href, textContent: text, target: '_blank', rel: 'noopener' });
  card.append(
    'Pocket Avatar was made by ',
    link(CREDIT.site, `${CREDIT.by} at darlow.me`),
    '. ',
    link(CREDIT.code, 'It is open source'),
    '.',
  );
  const open = (on: boolean) => {
    card.hidden = !on;
    b.ariaExpanded = String(on);
  };
  b.onclick = e => {
    e.stopPropagation();
    open(card.hidden);
  };
  card.onclick = e => e.stopPropagation();
  const away = () => open(false),
    esc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') open(false);
    };
  document.addEventListener('click', away);
  document.addEventListener('keydown', esc);
  return {
    parts: [b, card],
    remove() {
      document.removeEventListener('click', away);
      document.removeEventListener('keydown', esc);
    },
  };
}
