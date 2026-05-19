// src/components/OutlierManagement.jsx
import { useState, useEffect } from 'react';

export default function OutlierManagement() {
  const [datasetFolder, setDatasetFolder] = useState('nettoyes');
  const [datasets, setDatasets] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [selectedDatasetInfo, setSelectedDatasetInfo] = useState(null);
  const [outlierAnalysis, setOutlierAnalysis] = useState(null);
  const [newName, setNewName] = useState('');
  const [applyFeatureEng, setApplyFeatureEng] = useState(true);
  const [loading, setLoading] = useState(false);
  const [creating, setCreating] = useState(false);
  const [toastMessage, setToastMessage] = useState(null);
  const [showAnalysis, setShowAnalysis] = useState(false);
  const [analysisSourceFolder, setAnalysisSourceFolder] = useState('');

  const API_BASE = 'http://localhost:8000';

  useEffect(() => {
    fetchDatasets();
  }, [datasetFolder]);

  useEffect(() => {
    if (toastMessage) {
      const timer = setTimeout(() => setToastMessage(null), 3000);
      return () => clearTimeout(timer);
    }
  }, [toastMessage]);

  const fetchDatasets = async () => {
    try {
      let url = '';
      if (datasetFolder === 'nettoyes') {
        url = `${API_BASE}/api/cleaning/datasets`;
      } else if (datasetFolder === 'with_outliers') {
        url = `${API_BASE}/api/cleaning/with_outliers`;
      } else {
        url = `${API_BASE}/api/cleaning/without_outliers`;
      }
      const res = await fetch(url);
      const data = await res.json();
      setDatasets(data);
      setSelectedId(null);
      setSelectedDatasetInfo(null);
    } catch (error) {
      console.error('Erreur:', error);
    }
  };

  const analyzeOutliers = async () => {
    if (!selectedId) {
      setToastMessage("Sélectionnez un dataset d'abord");
      return;
    }
    
    setLoading(true);
    setAnalysisSourceFolder(datasetFolder);
    try {
      const res = await fetch(`${API_BASE}/api/cleaning/analyze_outliers`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          dataset_id: selectedId,
          source_folder: datasetFolder
        })
      });
      const data = await res.json();
      setOutlierAnalysis(data);
      setShowAnalysis(true);
    } catch (error) {
      setToastMessage("Erreur analyse: " + error.message);
    }
    setLoading(false);
  };

  const createSplits = async () => {
    if (!selectedId) {
      setToastMessage("Sélectionnez un dataset");
      return;
    }
    if (!newName.trim()) {
      setToastMessage("Donnez un nom pour les nouveaux datasets");
      return;
    }
    
    setCreating(true);
    try {
      const res = await fetch(`${API_BASE}/api/cleaning/create_splits`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          dataset_id: selectedId, 
          new_name: newName,
          apply_feature_engineering: applyFeatureEng
        })
      });
      const data = await res.json();
      
      if (res.ok) {
        setToastMessage(`✅ Créé ! Avec outliers: ${data.stats.with_outliers.rows} lignes, Sans outliers: ${data.stats.without_outliers.rows} lignes\nNouvelles features: ${data.stats.new_features.join(', ')}`);
        setNewName('');
        setShowAnalysis(false);
        // Rafraîchir la liste des datasets
        fetchDatasets();
      } else {
        setToastMessage("❌ Erreur création");
      }
    } catch (error) {
      setToastMessage("❌ Erreur: " + error.message);
    }
    setCreating(false);
  };

  const getFolderTitle = () => {
    if (datasetFolder === 'nettoyes') return '📁 Datasets Nettoyés';
    if (datasetFolder === 'with_outliers') return '⚠️ Datasets Avec Outliers';
    return '✅ Datasets Sans Outliers';
  };

  const getFolderIcon = () => {
    if (datasetFolder === 'nettoyes') return '📁';
    if (datasetFolder === 'with_outliers') return '⚠️';
    return '✅';
  };

  const AnalysisModal = () => {
    if (!showAnalysis || !outlierAnalysis) return null;
    
    const outliersPerCol = outlierAnalysis.outliers_per_column || {};
    const sortedCols = Object.entries(outliersPerCol).sort((a, b) => b[1] - a[1]);
    
    return (
      <div style={modalOverlay} onClick={() => setShowAnalysis(false)}>
        <div style={modalStyle} onClick={e => e.stopPropagation()}>
          <div style={modalHeader}>
            <h3>📊 Analyse des valeurs aberrantes - {getFolderIcon()} {analysisSourceFolder}</h3>
            <button onClick={() => setShowAnalysis(false)} style={closeBtn}>✕</button>
          </div>
          <div style={modalBody}>
            <div style={statsGrid}>
              <div style={statCard}>📊 Total lignes: {outlierAnalysis.total_rows}</div>
              <div style={statCard}>⚠️ Lignes aberrantes: {outlierAnalysis.outliers_count}</div>
              <div style={statCard}>✅ Lignes propres: {outlierAnalysis.clean_rows}</div>
              <div style={statCard}>📈 % aberrantes: {((outlierAnalysis.outliers_count / outlierAnalysis.total_rows) * 100).toFixed(1)}%</div>
            </div>
            
            {sortedCols.length > 0 && (
              <div style={section}>
                <h4 style={sectionTitle}>📋 Colonnes avec valeurs aberrantes</h4>
                <div style={tableWrapper}>
                  <table style={table}>
                    <thead>
                      <tr><th style={th}>Colonne</th><th style={th}>Nombre</th><th style={th}>Barre</th></tr>
                    </thead>
                    <tbody>
                      {sortedCols.map(([col, count]) => {
                        const maxCount = sortedCols[0]?.[1] || 1;
                        const width = (count / maxCount) * 100;
                        return (
                          <tr key={col}>
                            <td style={td}><code>{col}</code></td>
                            <td style={td}>{count}</td>
                            <td style={td}>
                              <div style={{ background: '#334155', borderRadius: 4, height: 20, width: '100%' }}>
                                <div style={{ background: '#ef4444', borderRadius: 4, height: 20, width: `${width}%`, display: 'flex', alignItems: 'center', justifyContent: 'flex-end', paddingRight: 8, fontSize: 11, color: '#fff' }}>
                                  {width > 15 ? `${count}` : ''}
                                </div>
                              </div>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
            
            {outlierAnalysis.message && (
              <div style={infoBox}>
                <strong>ℹ️ Information:</strong> {outlierAnalysis.message}
              </div>
            )}
            
            <div style={infoBox}>
              <strong>💡 Information:</strong>
              <ul style={{ margin: '8px 0 0 20px', fontSize: 13 }}>
                <li>Les valeurs aberrantes sont détectées via la méthode IQR (Q1 - 1.5×IQR / Q3 + 1.5×IQR)</li>
                <li>L'analyse ignore les colonnes de features générées (car_age, km_per_year, luxury_brand_flag, log_price)</li>
                <li>Le Feature Engineering ajoutera: car_age, km_per_year, luxury_brand_flag, <strong>log_price</strong></li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    );
  };

  const Toast = () => {
    if (!toastMessage) return null;
    return <div style={toastStyle}>{toastMessage}</div>;
  };

  const handleSelectDataset = (ds) => {
    setSelectedId(ds.id);
    setSelectedDatasetInfo(ds);
    setNewName(ds.name);
  };

  return (
    <div style={container}>
      <Toast />
      <AnalysisModal />
      
      <h2 style={title}>🔬 Gestion des Outliers & Feature Engineering</h2>
      <p style={subtitle}>Analysez les valeurs aberrantes et créez deux versions de votre dataset</p>
      
      {/* Navigation entre les dossiers */}
      <div style={folderTabs}>
        <button onClick={() => setDatasetFolder('nettoyes')} style={{ ...folderTab, ...(datasetFolder === 'nettoyes' ? folderTabActive : {}) }}>
          📁 Datasets Nettoyés
        </button>
        <button onClick={() => setDatasetFolder('with_outliers')} style={{ ...folderTab, ...(datasetFolder === 'with_outliers' ? folderTabActive : {}) }}>
          ⚠️ Avec Outliers
        </button>
        <button onClick={() => setDatasetFolder('without_outliers')} style={{ ...folderTab, ...(datasetFolder === 'without_outliers' ? folderTabActive : {}) }}>
          ✅ Sans Outliers
        </button>
      </div>
      
      <div style={twoColumns}>
        <div style={card}>
          <div style={cardTitle}>{getFolderTitle()}</div>
          <div style={listContainer}>
            {datasets.map(ds => (
              <div 
                key={ds.id} 
                onClick={() => handleSelectDataset(ds)}
                style={{ ...listItem, ...(selectedId === ds.id ? listItemActive : {}) }}
              >
                <span>📄</span>
                <div style={{ flex: 1 }}>
                  <div style={{ fontWeight: 500 }}>{ds.name}</div>
                  <div style={{ fontSize: 11, color: '#64748b' }}>{ds.rows} lignes · {ds.columns} colonnes</div>
                </div>
                {selectedId === ds.id && <span>✓</span>}
              </div>
            ))}
            {datasets.length === 0 && (
              <div style={emptyState}>
                <div>📭</div>
                <div>Aucun dataset dans ce dossier</div>
                {datasetFolder === 'nettoyes' && <div style={{ fontSize: 12 }}>Importez d'abord un dataset dans l'onglet Dataset</div>}
              </div>
            )}
          </div>
        </div>
        
        <div style={rightPanel}>
          {/* Analyse des outliers - DISPONIBLE POUR TOUS LES DOSSIERS */}
          <div style={card}>
            <div style={cardTitle}>🔍 Analyse des outliers</div>
            <button onClick={analyzeOutliers} disabled={!selectedId || loading} style={{ ...analysisBtn, opacity: selectedId && !loading ? 1 : 0.5 }}>
              {loading ? '⏳ Analyse en cours...' : `📊 Analyser les valeurs aberrantes (${getFolderIcon()})`}
            </button>
            {outlierAnalysis && !showAnalysis && (
              <div style={previewStats}>
                <div>⚠️ {outlierAnalysis.outliers_count} lignes aberrantes</div>
                <div>✅ {outlierAnalysis.clean_rows} lignes propres</div>
              </div>
            )}
          </div>
          
          {/* Création des datasets - UNIQUEMENT POUR NETTOYES */}
          {datasetFolder === 'nettoyes' && (
            <div style={card}>
              <div style={cardTitle}>⚙️ Création des datasets</div>
              
              <div style={formGroup}>
                <label style={label}>Nom de base</label>
                <input type="text" value={newName} onChange={e => setNewName(e.target.value)} style={inputStyle} placeholder="ex: voitures_analyse" />
                <div style={{ fontSize: 11, color: '#64748b', marginTop: 4 }}>
                  Deux datasets seront créés: {newName}_with_outliers et {newName}_without_outliers
                </div>
              </div>
              
              <div style={formGroup}>
                <label style={label}>✨ Feature Engineering</label>
                <div style={checkboxRow}>
                  <input type="checkbox" checked={applyFeatureEng} onChange={e => setApplyFeatureEng(e.target.checked)} style={{ width: 18, height: 18, cursor: 'pointer' }} />
                  <span>Ajouter les features (car_age, km_per_year, luxury_brand_flag, <strong>log_price</strong>)</span>
                </div>
              </div>
              
              <button onClick={createSplits} disabled={!selectedId || !newName.trim() || creating} style={{ ...createBtn, opacity: selectedId && newName.trim() && !creating ? 1 : 0.5 }}>
                {creating ? '⏳ Création en cours...' : '🚀 Créer les deux datasets'}
              </button>
            </div>
          )}
          
          {datasetFolder !== 'nettoyes' && (
            <div style={infoCard}>
              <div style={cardTitle}>ℹ️ Information</div>
              <div style={infoRow}>
                <span>Les datasets dans ce dossier contiennent déjà</span>
              </div>
              <div style={infoRow}>
                <span>✨ les features: car_age, km_per_year, luxury_brand_flag, log_price</span>
              </div>
              <div style={infoRow}>
                <span>💡 Vous pouvez analyser leurs outliers</span>
              </div>
            </div>
          )}
          
          <div style={infoCard}>
            <div style={cardTitle}>📂 Dossiers disponibles</div>
            <div style={infoRow}>
              <span>📁 datasets_nettoyes</span>
              <span style={badge}>Datasets après nettoyage simple</span>
            </div>
            <div style={infoRow}>
              <span>📁 datasets_with_outliers</span>
              <span style={badge}>Avec outliers + features (car_age, km_per_year, luxury_brand_flag, log_price)</span>
            </div>
            <div style={infoRow}>
              <span>📁 datasets_without_outliers</span>
              <span style={badge}>Sans outliers + features (car_age, km_per_year, luxury_brand_flag, log_price)</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// Styles (inchangés)
const container = { padding: 20, maxWidth: 1400, margin: '0 auto' };
const title = { fontSize: 24, fontWeight: 600, marginBottom: 8, color: '#e2e8f0' };
const subtitle = { fontSize: 14, color: '#94a3b8', marginBottom: 24 };

const folderTabs = { display: 'flex', gap: 12, marginBottom: 20, borderBottom: '1px solid #334155', paddingBottom: 12 };
const folderTab = { padding: '8px 20px', background: 'transparent', border: 'none', color: '#94a3b8', cursor: 'pointer', borderRadius: 8, fontSize: 14 };
const folderTabActive = { background: '#3b82f6', color: 'white' };

const twoColumns = { display: 'grid', gridTemplateColumns: '1fr 400px', gap: 24 };
const card = { background: '#1e293b', borderRadius: 12, border: '1px solid #334155', overflow: 'hidden' };
const cardTitle = { padding: '16px 20px 8px 20px', fontSize: 12, fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase' };
const listContainer = { maxHeight: 400, overflowY: 'auto', padding: '0 12px 12px 12px' };
const listItem = { display: 'flex', alignItems: 'center', gap: 12, padding: 12, borderRadius: 8, cursor: 'pointer', marginBottom: 8, background: '#0f172a', border: '1px solid #334155' };
const listItemActive = { borderColor: '#3b82f6', background: '#1e3a5f' };
const emptyState = { textAlign: 'center', padding: 40, color: '#64748b', fontSize: 14 };
const rightPanel = { display: 'flex', flexDirection: 'column', gap: 20 };
const analysisBtn = { width: 'calc(100% - 40px)', margin: '8px 20px 20px', padding: 12, background: '#3b82f6', border: 'none', borderRadius: 8, fontSize: 14, fontWeight: 500, color: 'white', cursor: 'pointer' };
const previewStats = { display: 'flex', justifyContent: 'space-between', padding: '12px 20px', borderTop: '1px solid #334155', background: '#0f172a' };
const formGroup = { padding: '12px 20px' };
const label = { display: 'block', fontSize: 12, fontWeight: 500, color: '#94a3b8', marginBottom: 8 };
const inputStyle = { width: '100%', padding: 10, background: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#e2e8f0', outline: 'none' };
const checkboxRow = { display: 'flex', alignItems: 'center', gap: 10, marginTop: 8 };
const createBtn = { width: 'calc(100% - 40px)', margin: '8px 20px 20px', padding: 12, background: '#10b981', border: 'none', borderRadius: 8, fontSize: 14, fontWeight: 500, color: 'white', cursor: 'pointer' };
const infoCard = { background: '#1e293b', borderRadius: 12, border: '1px solid #334155', padding: '0 0 16px 0' };
const infoRow = { display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '12px 20px', borderBottom: '1px solid #334155' };
const badge = { fontSize: 11, background: '#0f172a', padding: '4px 10px', borderRadius: 20, color: '#94a3b8' };
const infoNote = { padding: '12px 20px', fontSize: 12, color: '#f59e0b', textAlign: 'center' };

const modalOverlay = { position: 'fixed', top: 0, left: 0, right: 0, bottom: 0, background: 'rgba(0,0,0,0.85)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 1000 };
const modalStyle = { background: '#1e293b', borderRadius: 16, maxWidth: '90vw', width: 900, maxHeight: '85vh', display: 'flex', flexDirection: 'column', border: '1px solid #334155' };
const modalHeader = { display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '16px 24px', borderBottom: '1px solid #334155' };
const closeBtn = { background: 'transparent', border: 'none', fontSize: 24, cursor: 'pointer', color: '#94a3b8' };
const modalBody = { padding: 24, overflow: 'auto', flex: 1 };
const statsGrid = { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12, marginBottom: 24 };
const statCard = { padding: 12, background: '#0f172a', borderRadius: 8, fontSize: 13, color: '#e2e8f0' };
const section = { marginTop: 20 };
const sectionTitle = { fontSize: 14, fontWeight: 600, color: '#e2e8f0', marginBottom: 12 };
const tableWrapper = { overflowX: 'auto' };
const table = { width: '100%', borderCollapse: 'collapse', fontSize: 13 };
const th = { padding: 10, textAlign: 'left', background: '#0f172a', borderBottom: '1px solid #334155', color: '#94a3b8' };
const td = { padding: 10, borderBottom: '1px solid #334155', color: '#e2e8f0' };
const infoBox = { marginTop: 24, padding: 16, background: '#0f172a', borderRadius: 8, fontSize: 13, color: '#94a3b8' };
const toastStyle = { position: 'fixed', bottom: 20, right: 20, background: '#1e293b', color: '#e2e8f0', padding: '12px 24px', borderRadius: 8, border: '1px solid #3b82f6', zIndex: 2000 };