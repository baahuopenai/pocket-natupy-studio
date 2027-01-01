// Draws the stars of this repository over time, light and dark: node scripts/stars.mjs OUTDIR   (GITHUB_TOKEN and GITHUB_REPOSITORY from the workflow)
import fs from 'node:fs';
const out = process.argv[2] ?? '.',
  repo = process.env.GITHUB_REPOSITORY ?? 'kerpopule/pocket-avatar',
  head = {
    accept: 'application/vnd.github.star+json',
    ...(process.env.GITHUB_TOKEN ? { authorization: `Bearer ${process.env.GITHUB_TOKEN}` } : {}),
  };
const ask = async path => {
  const r = await fetch(`https://api.github.com/repos/${repo}${path}`, { headers: head });
  if (!r.ok) throw new Error(`GitHub says ${r.status}`);
  return r.json();
};
const about = await ask(''),
  born = Date.parse(about.created_at),
  now = Date.now(),
  total = about.stargazers_count,
  pages = Math.ceil(total / 100),
  points = [[born, 0]];
// GitHub shows the first 40,000. With very many stars 40 pages spread over all of them are enough for the line.
const last = Math.min(pages, 400),
  wanted = [
    ...new Set(
      Array.from({ length: Math.min(last, 40) }, (_, i) => Math.round(1 + (i * (last - 1)) / Math.max(1, Math.min(last, 40) - 1))),
    ),
  ];
for (const page of wanted) {
  const stars = await ask(`/stargazers?per_page=100&page=${page}`);
  stars.forEach((s, i) => points.push([Date.parse(s.starred_at), (page - 1) * 100 + i + 1]));
}
points.push([now, total]);

const W = 900,
  H = 420,
  L = 70,
  R = 34,
  T = 74,
  B = 52,
  nice = n => [1, 2, 5, 10].map(k => k * 10 ** Math.floor(Math.log10(Math.max(1, n / 4)))).find(k => n / k <= 5),
  step = nice(total),
  top = Math.max(4, Math.ceil((total * 1.05) / step) * step),
  span = now - born,
  x = t => L + ((t - born) / span) * (W - L - R),
  y = n => H - B - (n / top) * (H - T - B),
  day = t =>
    span < 3 * 864e5
      ? new Date(t).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', timeZone: 'UTC' })
      : new Date(t).toLocaleDateString(
          'en-US',
          span > 300 * 864e5 ? { month: 'short', year: 'numeric', timeZone: 'UTC' } : { month: 'short', day: 'numeric', timeZone: 'UTC' },
        );
const some = points.length > 400 ? points.filter((_, i) => i % Math.ceil(points.length / 400) === 0 || i === points.length - 1) : points,
  // A star is a step up, not a slope from the one before.
  line = some.map(([t, n], i) => (i ? `H${x(t).toFixed(1)}V${y(n).toFixed(1)}` : `M${x(t).toFixed(1)} ${y(n).toFixed(1)}`)).join(''),
  rows = Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step),
  days = [...new Map([0, 0.25, 0.5, 0.75, 1].map(k => [day(born + k * span), born + k * span])).entries()];
const draw = ({
  back,
  ink,
  soft,
  grid,
}) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif" role="img" aria-label="${total} stars">
<defs><linearGradient id="l" x1="0" x2="1"><stop stop-color="#ff8f5c"/><stop offset=".55" stop-color="#ffc35c"/><stop offset="1" stop-color="#c98bff"/></linearGradient><linearGradient id="f" x2="0" y2="1"><stop stop-color="#ffb35c" stop-opacity=".32"/><stop offset="1" stop-color="#ffb35c" stop-opacity="0"/></linearGradient></defs>
<rect width="${W}" height="${H}" rx="18" fill="${back}"/>
<text x="${L - 38}" y="44" font-size="22" font-weight="600" fill="${ink}">Stars over time</text><text x="${W - R}" y="44" font-size="22" font-weight="600" fill="${ink}" text-anchor="end">★ ${total.toLocaleString('en-US')}</text>
${rows.map(n => `<path d="M${L} ${y(n).toFixed(1)}H${W - R}" stroke="${grid}"/><text x="${L - 12}" y="${(y(n) + 5).toFixed(1)}" font-size="14" fill="${soft}" text-anchor="end">${n.toLocaleString('en-US')}</text>`).join('')}
${days.map(([d, t], i) => `<text x="${x(t).toFixed(1)}" y="${H - 20}" font-size="14" fill="${soft}" text-anchor="${i === 0 ? 'start' : i === days.length - 1 ? 'end' : 'middle'}">${d}</text>`).join('')}
<path d="${line}V${y(0)}H${L}Z" fill="url(#f)"/><path d="${line}" fill="none" stroke="url(#l)" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>
<circle cx="${x(now).toFixed(1)}" cy="${y(total).toFixed(1)}" r="7" fill="#c98bff"/>
</svg>
`;
fs.mkdirSync(out, { recursive: true });
fs.writeFileSync(`${out}/stars.svg`, draw({ back: '#fffaf5', ink: '#1d1a26', soft: '#6b6577', grid: '#eee4da' }));
fs.writeFileSync(`${out}/stars-dark.svg`, draw({ back: '#14131a', ink: '#f6f2ff', soft: '#9d97ad', grid: '#2a2834' }));
console.log(total, 'stars');
