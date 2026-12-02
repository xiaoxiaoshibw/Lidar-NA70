// Workbench navigation: production routes are served by FastAPI, Vite uses HTML entries.
const PAGES = [
  { key: 'main', label: '主工作台', sub: '回放 · 建图', href: '/', devHref: '/' },
  { key: 'wire', label: '细线与动态目标', sub: '2.5D SLAM · 跟踪展示', href: '/wire/', devHref: '/wire.html' },
];

function currentPage(): string {
  const path = window.location.pathname;
  if (path.startsWith('/wire')) return 'wire';
  return 'main';
}

export function PageNav() {
  const current = currentPage();
  return (
    <nav className="page-nav" aria-label="工作台切换">
      {PAGES.map((page) => (
        <a key={page.key}
           href={import.meta.env.DEV ? page.devHref : page.href}
           className={page.key === current ? 'active' : ''}>
          <strong>{page.label}</strong>
          <small>{page.sub}</small>
        </a>
      ))}
    </nav>
  );
}
