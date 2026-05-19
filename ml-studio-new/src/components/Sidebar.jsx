const NAV = [
  { id: 0, label: 'Dashboard', icon: '⊞' },
  { id: 1, label: 'Entraînement', icon: '▷' },
  { id: 2, label: 'Dataset', icon: '⊟' },
  { id: 3, label: 'Visualisations', icon: '◈' },
  { id: 4, label: 'MLOps', icon: '⊕' },
];

export default function Sidebar({ tab, setTab, activeDataset }) {
  return (
    <div style={s.sidebar}>
      <div style={s.logo}>
        <span style={s.logoMark}>ML</span>
        <span style={s.logoText}>Studio</span>
      </div>

      <nav style={s.nav}>
        {NAV.map(n => (
          <button key={n.id} onClick={() => setTab(n.id)}
            style={{ ...s.navItem, ...(tab === n.id ? s.navActive : {}) }}>
            <span style={s.navIcon}>{n.icon}</span>
            <span>{n.label}</span>
          </button>
        ))}
      </nav>

      <div style={s.spacer} />

      {activeDataset && (
        <div style={s.dsCard}>
          <div style={s.dsLabel}>Dataset actif</div>
          <div style={s.dsName}>{activeDataset.name}</div>
          <div style={s.dsMeta}>{activeDataset.rows} lignes · {activeDataset.features} features</div>
          {activeDataset.maxPrice != null && (
            <div style={s.dsPrice}>Seuil max : {activeDataset.maxPrice}</div>
          )}
        </div>
      )}
    </div>
  );
}

const s = {
  sidebar: {
    width: 200,
    flexShrink: 0,
    background: 'var(--bg2)',
    borderRight: '1px solid var(--border)',
    display: 'flex',
    flexDirection: 'column',
    padding: '0 8px 12px',
  },
  logo: {
    padding: '18px 8px 16px',
    display: 'flex',
    alignItems: 'baseline',
    gap: 6,
    borderBottom: '1px solid var(--border)',
    marginBottom: 8,
  },
  logoMark: {
    fontFamily: 'var(--font-mono)',
    fontSize: 16,
    fontWeight: 700,
    color: 'var(--accent)',
    background: 'var(--accent-dim)',
    padding: '2px 6px',
    borderRadius: 4,
  },
  logoText: { fontSize: 14, fontWeight: 500, color: 'var(--text)' },
  nav: { display: 'flex', flexDirection: 'column', gap: 2 },
  navItem: {
    display: 'flex',
    alignItems: 'center',
    gap: 10,
    padding: '9px 12px',
    fontSize: 13,
    color: 'var(--text2)',
    background: 'transparent',
    borderRadius: 'var(--radius)',
    textAlign: 'left',
    border: 'none',
    cursor: 'pointer',
    transition: 'all 0.12s',
    width: '100%',
  },
  navActive: {
    background: 'var(--accent-dim)',
    color: 'var(--text)',
    fontWeight: 500,
  },
  navIcon: { fontSize: 14, opacity: 0.7 },
  spacer: { flex: 1 },
  dsCard: {
    background: 'var(--bg3)',
    border: '1px solid var(--border2)',
    borderRadius: 'var(--radius)',
    padding: '10px 12px',
    margin: '8px 0 0',
  },
  dsLabel: { fontSize: 9, color: 'var(--text3)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 4 },
  dsName: { fontSize: 12, fontWeight: 500, color: 'var(--text)', fontFamily: 'var(--font-mono)' },
  dsMeta: { fontSize: 11, color: 'var(--text3)', marginTop: 2 },
  dsPrice: { fontSize: 11, color: 'var(--accent)', marginTop: 4 },
};
