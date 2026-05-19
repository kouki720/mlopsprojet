import { useState } from 'react';
import { EXPERIMENTS } from '../data/models';

export default function MLOps() {
  const [experiments, setExperiments] = useState(EXPERIMENTS);
  const [activeExp, setActiveExp] = useState(14);
  const [rollingBack, setRollingBack] = useState(null);

  const handleRollback = (id) => {
    setRollingBack(id);
    setTimeout(() => {
      setActiveExp(id);
      setExperiments(prev => prev.map(e => ({ ...e, active: e.id === id })));
      setRollingBack(null);
    }, 1200);
  };

  const active = experiments.find(e => e.active);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Summary banner */}
      <div style={s.banner}>
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          <div style={s.greenDot} />
          <span style={{ fontSize: 12, color: 'var(--text2)' }}>Expérimentation active :</span>
          <span style={{ fontSize: 13, fontWeight: 500, color: 'var(--text)', fontFamily: 'var(--font-mono)' }}>
            Exp #{active?.id} — {active?.models.join(' + ')}
          </span>
        </div>
        <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
          <div style={s.metaPill}>MLflow v2.11</div>
          <div style={s.metaPill}>iris_v3.csv · sha:4f8a</div>
          <button style={s.btn}>↓ Export all CSV</button>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 340px', gap: 16 }}>
        {/* Experiments table */}
        <div style={s.card}>
          <div style={s.cardTitle}>Historique des expérimentations</div>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
            <thead>
              <tr>
                {['#', 'Modèles', 'Accuracy', 'F1', 'Durée', 'Statut', ''].map(h => (
                  <th key={h} style={s.th}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {experiments.map(exp => (
                <tr key={exp.id} style={{ background: exp.active ? 'rgba(16,185,129,0.05)' : 'transparent', transition: 'background 0.3s' }}>
                  <td style={s.td}>
                    <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text3)', fontSize: 12 }}>#{exp.id}</span>
                  </td>
                  <td style={s.td}>
                    <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                      {exp.models.map(m => (
                        <span key={m} style={s.modelTag}>{m}</span>
                      ))}
                    </div>
                  </td>
                  <td style={s.td}>
                    <span style={{ fontFamily: 'var(--font-mono)', color: exp.active ? '#10B981' : 'var(--text)' }}>
                      {exp.accuracy}%
                    </span>
                  </td>
                  <td style={s.td}>
                    <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text2)' }}>{exp.f1}</span>
                  </td>
                  <td style={s.td}>
                    <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text3)', fontSize: 11 }}>{exp.duration}</span>
                  </td>
                  <td style={s.td}>
                    {exp.active ? (
                      <span style={s.activeBadge}>● actif</span>
                    ) : (
                      <span style={s.inactiveBadge}>archivé</span>
                    )}
                  </td>
                  <td style={s.td}>
                    {!exp.active && (
                      <button onClick={() => handleRollback(exp.id)}
                        disabled={rollingBack !== null}
                        style={{ ...s.rollbackBtn, opacity: rollingBack ? 0.5 : 1 }}>
                        {rollingBack === exp.id ? '⏳ …' : '↩ Rollback'}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Versions sidebar */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={s.card}>
            <div style={s.cardTitle}>Versions modèles</div>
            {[
              { model: 'XGBoost', version: 'v3.2', hash: 'a4f81c', date: '10 avr 2026' },
              { model: 'Random Forest', version: 'v2.1', hash: 'b9e23d', date: '8 avr 2026' },
              { model: 'KNN', version: 'v1.4', hash: 'c7d55a', date: '5 avr 2026' },
            ].map(v => (
              <div key={v.model} style={s.versionRow}>
                <div>
                  <div style={{ fontSize: 13, color: 'var(--text)' }}>{v.model}</div>
                  <div style={{ fontSize: 11, color: 'var(--text3)', marginTop: 2 }}>
                    {v.date} · <span style={{ fontFamily: 'var(--font-mono)' }}>{v.hash}</span>
                  </div>
                </div>
                <span style={s.versionBadge}>{v.version}</span>
              </div>
            ))}
          </div>

          <div style={s.card}>
            <div style={s.cardTitle}>Dataset versions (DVC)</div>
            {[
              { name: 'iris_v3.csv', rows: 150, sha: '4f8a2b', active: true },
              { name: 'iris_v2.csv', rows: 120, sha: '3e1c9d', active: false },
              { name: 'iris_v1.csv', rows: 100, sha: '1a8f2e', active: false },
            ].map(d => (
              <div key={d.name} style={{ ...s.versionRow, padding: '8px 0' }}>
                <div>
                  <div style={{ fontSize: 12, color: 'var(--text)', fontFamily: 'var(--font-mono)' }}>{d.name}</div>
                  <div style={{ fontSize: 11, color: 'var(--text3)', marginTop: 1 }}>{d.rows} lignes · {d.sha}</div>
                </div>
                {d.active && <span style={s.activeBadge}>actif</span>}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

const s = {
  banner: {
    display: 'flex', alignItems: 'center', justifyContent: 'space-between',
    padding: '12px 16px', background: 'var(--bg2)',
    border: '1px solid rgba(16,185,129,0.2)', borderRadius: 'var(--radius)',
  },
  greenDot: { width: 8, height: 8, borderRadius: '50%', background: '#10B981', flexShrink: 0 },
  metaPill: {
    fontSize: 11, padding: '3px 10px', background: 'var(--bg3)',
    border: '1px solid var(--border)', borderRadius: 4, color: 'var(--text3)',
    fontFamily: 'var(--font-mono)',
  },
  btn: {
    padding: '6px 12px', fontSize: 11, background: 'transparent',
    color: 'var(--text2)', border: '1px solid var(--border2)', borderRadius: 6,
    cursor: 'pointer', fontFamily: 'var(--font)',
  },
  card: { background: 'var(--bg2)', border: '1px solid var(--border)', borderRadius: 'var(--radius-lg)', padding: 16 },
  cardTitle: { fontSize: 10, fontWeight: 600, color: 'var(--text3)', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 12 },
  th: { textAlign: 'left', padding: '6px 10px', color: 'var(--text3)', fontWeight: 500, borderBottom: '1px solid var(--border)', fontSize: 11 },
  td: { padding: '10px 10px', borderBottom: '1px solid var(--border)' },
  activeBadge: { fontSize: 11, color: '#10B981', fontFamily: 'var(--font-mono)', background: 'rgba(16,185,129,0.1)', padding: '2px 8px', borderRadius: 4 },
  inactiveBadge: { fontSize: 11, color: 'var(--text3)', fontFamily: 'var(--font-mono)' },
  rollbackBtn: {
    padding: '4px 10px', fontSize: 11, background: 'transparent',
    color: 'var(--text2)', border: '1px solid var(--border)', borderRadius: 5,
    cursor: 'pointer', fontFamily: 'var(--font)',
  },
  modelTag: {
    fontSize: 10, padding: '2px 6px', background: 'var(--bg3)',
    border: '1px solid var(--border)', borderRadius: 4, color: 'var(--text2)',
    fontFamily: 'var(--font-mono)',
  },
  versionRow: {
    display: 'flex', justifyContent: 'space-between', alignItems: 'center',
    borderBottom: '1px solid var(--border)', padding: '10px 0',
  },
  versionBadge: {
    fontSize: 11, padding: '3px 8px', background: 'rgba(139,92,246,0.15)',
    color: 'var(--accent)', borderRadius: 4, fontFamily: 'var(--font-mono)',
  },
};
