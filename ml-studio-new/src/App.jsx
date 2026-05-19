// App.jsx
import { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Dashboard from './components/Dashboard';
import Training from './components/Training';
import DatasetView from './components/DatasetView';
import DatasetVisualization from './components/DatasetVisualization';
import MLOps from './components/MLOps';
import OutlierManagement from './components/OutlierManagement';
import { DATASETS } from './data/models';

// Tab index mapping
// 0: Dashboard, 1: Entraînement, 2: Dataset, 3: Visualisations, 4: Outliers, 5: MLOps

export default function App() {
  const [tab, setTab] = useState(0);
  const [selectedModels, setSelectedModels] = useState(['xgboost', 'random_forest', 'knn']);
  const [activeDataset, setActiveDataset] = useState(DATASETS[0]);
  const [mlflowStatus, setMlflowStatus] = useState('stopped');
  const [mlflowUrl, setMlflowUrl] = useState('');

  const API_BASE = 'http://localhost:8000';

  const TABS = ['Dashboard', 'Entraînement', 'Dataset', 'Visualisations', 'Outliers', 'MLOps'];

  // Vérifier le statut MLflow au chargement
  useEffect(() => {
    checkMlflowStatus();
  }, []);

  const checkMlflowStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/mlflow/status`);
      const data = await res.json();
      setMlflowStatus(data.status);
      if (data.url) setMlflowUrl(data.url);
    } catch (error) {
      console.error("Erreur vérification MLflow:", error);
    }
  };

  const handleMlflowAction = async () => {
    if (mlflowStatus === 'running') {
      // Arrêter MLflow
      try {
        const res = await fetch(`${API_BASE}/api/mlflow/stop`, { method: 'POST' });
        const data = await res.json();
        if (res.ok) {
          setMlflowStatus('stopped');
          alert('✅ MLflow arrêté avec succès');
        } else {
          alert('❌ Erreur: ' + data.message);
        }
      } catch (error) {
        alert('❌ Erreur lors de l\'arrêt de MLflow');
      }
    } else {
      // Démarrer MLflow et ouvrir le dashboard
      try {
        const res = await fetch(`${API_BASE}/api/mlflow/start`, { method: 'POST' });
        const data = await res.json();
        if (res.ok) {
          setMlflowStatus('running');
          setMlflowUrl(data.url);
          // Ouvrir le dashboard MLflow dans un nouvel onglet
          window.open(data.url, '_blank');
        } else {
          alert('❌ Erreur: ' + data.message);
        }
      } catch (error) {
        alert('❌ Erreur lors du démarrage de MLflow');
      }
      // Rafraîchir le statut après quelques secondes
      setTimeout(checkMlflowStatus, 2000);
    }
  };

  const toggleModel = (id) => {
    setSelectedModels(prev =>
      prev.includes(id) ? prev.filter(m => m !== id) : [...prev, id]
    );
  };

  return (
    <div style={styles.shell}>
      <Sidebar tab={tab} setTab={setTab} activeDataset={activeDataset} />
      <div style={styles.main}>
        <header style={styles.topbar}>
          <div style={styles.tabs}>
            {TABS.map((t, i) => (
              <button key={t} onClick={() => setTab(i)}
                style={{ ...styles.tab, ...(tab === i ? styles.tabActive : {}) }}>
                {t}
              </button>
            ))}
          </div>
          <div style={styles.headerRight}>
            <span style={styles.datasetBadge}>{activeDataset.name} · {activeDataset.rows} lignes</span>
            <button 
              onClick={handleMlflowAction}
              style={{ 
                ...styles.btnMlflow, 
                ...(mlflowStatus === 'running' ? styles.btnMlflowRunning : styles.btnMlflowStopped)
              }}
            >
              {mlflowStatus === 'running' ? '🛑 Arrêter MLflow' : '🚀 Lancer MLflow'}
            </button>
            <button style={styles.btnPrimary}>▷ Entraîner</button>
          </div>
        </header>

        <main style={styles.content}>
          {tab === 0 && <Dashboard selectedModels={selectedModels} toggleModel={toggleModel} />}
          {tab === 1 && <Training selectedModels={selectedModels} toggleModel={toggleModel} />}
          {tab === 2 && <DatasetView activeDataset={activeDataset} setActiveDataset={setActiveDataset} />}
          {tab === 3 && <DatasetVisualization activeDataset={activeDataset} />}
          {tab === 4 && <OutlierManagement />}
          {tab === 5 && <MLOps />}
        </main>
      </div>
    </div>
  );
}

const styles = {
  shell: { display: 'flex', height: '100vh', overflow: 'hidden', background: 'var(--bg)' },
  main: { flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' },
  topbar: {
    display: 'flex', alignItems: 'center', justifyContent: 'space-between',
    padding: '10px 20px',
    borderBottom: '1px solid var(--border)',
    background: 'var(--bg2)',
    flexShrink: 0,
  },
  tabs: { display: 'flex', gap: 3 },
  tab: {
    padding: '6px 14px', fontSize: 12,
    borderRadius: 7, background: 'transparent',
    color: 'var(--text2)', border: '1px solid transparent',
    cursor: 'pointer', fontFamily: 'var(--font)',
    transition: 'all 0.12s',
  },
  tabActive: {
    background: 'var(--bg3)', border: '1px solid var(--border2)',
    color: 'var(--text)', fontWeight: 500,
  },
  headerRight: { display: 'flex', alignItems: 'center', gap: 10 },
  datasetBadge: {
    fontSize: 11, color: 'var(--text3)', fontFamily: 'var(--font-mono)',
    background: 'var(--bg3)', padding: '4px 10px',
    borderRadius: 6, border: '1px solid var(--border)',
  },
  btnMlflow: {
    padding: '7px 16px',
    borderRadius: 7, fontSize: 12, fontWeight: 500,
    fontFamily: 'var(--font)', border: 'none', cursor: 'pointer',
    transition: 'opacity 0.15s',
  },
  btnMlflowStopped: {
    background: '#8b5cf6', color: '#fff',
  },
  btnMlflowRunning: {
    background: '#ef4444', color: '#fff',
  },
  btnPrimary: {
    padding: '7px 16px', background: 'var(--accent)', color: '#fff',
    borderRadius: 7, fontSize: 12, fontWeight: 500,
    fontFamily: 'var(--font)', border: 'none', cursor: 'pointer',
    transition: 'opacity 0.15s',
  },
  content: { flex: 1, overflowY: 'auto', padding: '20px' },
};