// src/components/Dashboard.jsx
import { useState, useEffect } from 'react';

export default function Dashboard({ selectedModels, toggleModel }) {
  const [stats, setStats] = useState({
    brutCount: 0,
    nettoyeCount: 0,
    withOutliersCount: 0,
    withoutOutliersCount: 0,
    pretrainedCount: 0
  });
  
  const [bestResults, setBestResults] = useState({
    random_forest: { r2: null, run_name: null, timestamp: null },
    xgboost: { r2: null, run_name: null, timestamp: null },
    gradient_boosting: { r2: null, run_name: null, timestamp: null },
    adaboost: { r2: null, run_name: null, timestamp: null },
    decision_tree: { r2: null, run_name: null, timestamp: null },
    linear_regression: { r2: null, run_name: null, timestamp: null },
    svr: { r2: null, run_name: null, timestamp: null }
  });
  
  const [loading, setLoading] = useState(true);
  const API_BASE = 'http://localhost:8000';

  useEffect(() => {
    fetchStats();
    fetchBestResults();
  }, []);

  const fetchStats = async () => {
    try {
      const [brutRes, nettoyeRes, withRes, withoutRes, pretrainedWithRes, pretrainedWithoutRes] = await Promise.all([
        fetch(`${API_BASE}/api/datasets/bruts`),
        fetch(`${API_BASE}/api/datasets/nettoyes`),
        fetch(`${API_BASE}/api/cleaning/with_outliers`),
        fetch(`${API_BASE}/api/cleaning/without_outliers`),
        fetch(`${API_BASE}/api/visualization/pretrained/with_outliers`),
        fetch(`${API_BASE}/api/visualization/pretrained/without_outliers`)
      ]);
      
      const brut = await brutRes.json();
      const nettoye = await nettoyeRes.json();
      const withOutliers = await withRes.json();
      const withoutOutliers = await withoutRes.json();
      const pretrainedWith = await pretrainedWithRes.json();
      const pretrainedWithout = await pretrainedWithoutRes.json();
      
      setStats({
        brutCount: brut.length,
        nettoyeCount: nettoye.length,
        withOutliersCount: withOutliers.length,
        withoutOutliersCount: withoutOutliers.length,
        pretrainedCount: pretrainedWith.length + pretrainedWithout.length
      });
    } catch (error) {
      console.error('Erreur chargement stats:', error);
    }
  };

  const fetchBestResults = async () => {
    setLoading(true);
    try {
      // Récupérer les meilleurs résultats depuis MLflow
      const res = await fetch(`${API_BASE}/api/training/best_results`);
      if (res.ok) {
        const data = await res.json();
        if (data.best_results) {
          setBestResults(data.best_results);
        }
      }
    } catch (error) {
      console.error('Erreur chargement meilleurs résultats:', error);
    }
    setLoading(false);
  };

  const models = [
    { id: 'random_forest', name: 'Random Forest', color: '#10b981' },
    { id: 'xgboost', name: 'XGBoost', color: '#3b82f6' },
    { id: 'gradient_boosting', name: 'Gradient Boosting', color: '#8b5cf6' },
    { id: 'adaboost', name: 'AdaBoost', color: '#f59e0b' },
    { id: 'decision_tree', name: 'Decision Tree', color: '#ef4444' },
    { id: 'linear_regression', name: 'Linear Regression', color: '#ec4899' },
    { id: 'svr', name: 'SVR', color: '#06b6d4' }
  ];

  const metrics = [
    { 
      label: '📁 Datasets bruts', 
      value: stats.brutCount, 
      description: 'Fichiers CSV importés',
      icon: '📂'
    },
    { 
      label: '✨ Datasets nettoyés', 
      value: stats.nettoyeCount, 
      description: 'Après filtrage prix/doublons',
      icon: '🧹'
    },
    { 
      label: '⚠️ Avec outliers', 
      value: stats.withOutliersCount, 
      description: 'Versions avec outliers',
      icon: '⚠️'
    },
    { 
      label: '✅ Sans outliers', 
      value: stats.withoutOutliersCount, 
      description: 'Versions sans outliers',
      icon: '✅'
    },
    { 
      label: '🔧 Datasets prétraités', 
      value: stats.pretrainedCount, 
      description: 'Encodés + split train/test',
      icon: '⚙️'
    },
    { 
      label: '🤖 Modèles disponibles', 
      value: `${selectedModels.length} / ${models.length}`, 
      description: 'Actifs / Total',
      icon: '🧠'
    }
  ];

  const getBestR2Display = (modelId) => {
    const result = bestResults[modelId];
    if (result && result.r2 !== null && result.r2 !== undefined) {
      return `${(result.r2 * 100).toFixed(2)}%`;
    }
    return '—';
  };

  const getBestR2Color = (modelId) => {
    const result = bestResults[modelId];
    if (!result || result.r2 === null) return '#64748b';
    if (result.r2 >= 0.9) return '#10b981';
    if (result.r2 >= 0.7) return '#f59e0b';
    return '#ef4444';
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Statistiques des datasets */}
      <div style={s.statsGrid}>
        {metrics.map(m => (
          <div key={m.label} style={s.metricCard}>
            <div style={s.metricIcon}>{m.icon}</div>
            <div>
              <div style={s.metricLabel}>{m.label}</div>
              <div style={s.metricVal}>{m.value}</div>
              <div style={s.metricDesc}>{m.description}</div>
            </div>
          </div>
        ))}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
        {/* Sélection des modèles */}
        <div style={s.card}>
          <div style={s.cardTitle}>🎯 Modèles sélectionnés</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
            {models.map(m => {
              const on = selectedModels.includes(m.id);
              return (
                <div key={m.id} onClick={() => toggleModel(m.id)}
                  style={{ ...s.modelRow, ...(on ? { borderColor: m.color + '44', background: m.color + '0D' } : {}) }}>
                  <div style={{ width: 8, height: 8, borderRadius: '50%', background: on ? m.color : 'var(--border2)', flexShrink: 0 }} />
                  <div style={{ flex: 1 }}>
                    <div style={{ fontSize: 13, color: on ? 'var(--text)' : 'var(--text2)', fontWeight: on ? 500 : 400 }}>{m.name}</div>
                  </div>
                  <span style={{ fontSize: 11, color: on ? m.color : 'var(--text3)', fontWeight: on ? 600 : 400 }}>
                    {on ? '✓ Actif' : 'Inactif'}
                  </span>
                </div>
              );
            })}
          </div>
        </div>

        {/* Meilleurs résultats */}
        <div style={s.card}>
          <div style={s.cardTitle}>🏆 Meilleurs R² par modèle</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {models.map(m => (
              <div key={m.id}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <div style={{ width: 10, height: 10, borderRadius: '50%', background: m.color }} />
                    <span style={{ fontSize: 12, color: 'var(--text2)' }}>{m.name}</span>
                  </div>
                  <span style={{ fontSize: 13, fontFamily: 'monospace', fontWeight: 600, color: getBestR2Color(m.id) }}>
                    {loading ? '...' : getBestR2Display(m.id)}
                  </span>
                </div>
                <div style={{ height: 5, background: 'var(--bg3)', borderRadius: 3, overflow: 'hidden' }}>
                  <div style={{ 
                    height: '100%', 
                    width: loading ? '0%' : `${(bestResults[m.id]?.r2 || 0) * 100}%`, 
                    background: m.color, 
                    borderRadius: 3,
                    transition: 'width 0.5s ease'
                  }} />
                </div>
                {bestResults[m.id]?.run_name && (
                  <div style={{ fontSize: 9, color: 'var(--text3)', marginTop: 4 }}>
                    {bestResults[m.id].run_name.slice(0, 30)}...
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Aperçu des performances */}
      <div style={s.card}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
          <div style={s.cardTitle}>📈 Comparaison des performances</div>
          <button 
            onClick={fetchBestResults} 
            style={s.btn}
            disabled={loading}
          >
            {loading ? '⏳ Chargement...' : '🔄 Rafraîchir'}
          </button>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {models.map(m => {
            const r2 = bestResults[m.id]?.r2 || 0;
            return (
              <div key={m.id}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5 }}>
                  <span style={{ fontSize: 12, color: 'var(--text2)' }}>{m.name}</span>
                  <span style={{ fontSize: 12, fontFamily: 'var(--font-mono)', color: m.color }}>
                    {loading ? '...' : `${(r2 * 100).toFixed(2)}%`}
                  </span>
                </div>
                <div style={{ height: 8, background: 'var(--bg3)', borderRadius: 4, overflow: 'hidden' }}>
                  <div style={{ 
                    height: '100%', 
                    width: loading ? '0%' : `${r2 * 100}%`, 
                    background: m.color, 
                    borderRadius: 4,
                    transition: 'width 0.5s ease'
                  }} />
                </div>
              </div>
            );
          })}
        </div>
        <div style={{ marginTop: 16, padding: 12, background: 'var(--bg3)', borderRadius: 8, fontSize: 12, color: 'var(--text3)' }}>
          <strong>💡 Info:</strong> Les meilleurs scores R² sont automatiquement mis à jour après chaque entraînement.
          {Object.values(bestResults).some(r => r.r2 !== null) && (
            <span style={{ display: 'block', marginTop: 8 }}>
              🏆 Meilleur modèle actuel: {' '}
              <strong style={{ color: '#10b981' }}>
                {Object.entries(bestResults).reduce((best, [id, data]) => 
                  (data.r2 || 0) > (best.r2 || 0) ? { name: models.find(m => m.id === id)?.name, r2: data.r2 } : best, 
                  { name: null, r2: 0 }
                ).name || 'Aucun'} 
                (R² = {((Object.values(bestResults).reduce((max, r) => Math.max(max, r.r2 || 0), 0)) * 100).toFixed(2)}%)
              </strong>
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

const s = {
  statsGrid: { display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 },
  metricCard: { 
    background: 'var(--bg2)', 
    border: '1px solid var(--border)', 
    borderRadius: 'var(--radius-lg)', 
    padding: '14px 16px',
    display: 'flex',
    alignItems: 'center',
    gap: 12
  },
  metricIcon: { fontSize: 28, opacity: 0.7 },
  metricLabel: { fontSize: 11, color: 'var(--text3)', marginBottom: 4 },
  metricVal: { fontSize: 24, fontWeight: 600, color: 'var(--text)', fontFamily: 'var(--font-mono)' },
  metricDesc: { fontSize: 10, color: 'var(--text3)', marginTop: 4 },
  card: { background: 'var(--bg2)', border: '1px solid var(--border)', borderRadius: 'var(--radius-lg)', padding: 16 },
  cardTitle: { fontSize: 10, fontWeight: 600, color: 'var(--text3)', textTransform: 'uppercase', letterSpacing: '0.07em', marginBottom: 12 },
  modelRow: {
    display: 'flex', alignItems: 'center', gap: 10,
    padding: '9px 12px', borderRadius: 7,
    border: '1px solid var(--border)', cursor: 'pointer', transition: 'all 0.13s',
  },
  btn: {
    padding: '5px 12px', fontSize: 11, background: 'transparent',
    color: 'var(--text2)', border: '1px solid var(--border2)', borderRadius: 6,
    cursor: 'pointer', fontFamily: 'var(--font)',
  },
};