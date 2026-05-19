import { useState, useRef, useEffect } from 'react';
import { Chart as ChartJS, CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend } from 'chart.js';
import { Bar } from 'react-chartjs-2';

ChartJS.register(CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend);

export default function DatasetView({ activeDataset, setActiveDataset }) {
  const [brutDatasets, setBrutDatasets] = useState([]);
  const [nettoyeDatasets, setNettoyeDatasets] = useState([]);
  const [selectedTab, setSelectedTab] = useState('brut');
  const [selectedId, setSelectedId] = useState(null);
  const [droppedFile, setDroppedFile] = useState(null);
  const [maxPrice, setMaxPrice] = useState(20000);
  const [saveName, setSaveName] = useState('');
  const [uploading, setUploading] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [showModal, setShowModal] = useState(false);
  const [modalContent, setModalContent] = useState(null);
  const [modalTitle, setModalTitle] = useState('');
  const [modalType, setModalType] = useState('');
  const [dragging, setDragging] = useState(false);
  const [toastMessage, setToastMessage] = useState(null);
  const fileRef = useRef();

  const API_BASE = 'http://localhost:8000';

  useEffect(() => {
    fetchDatasets();
  }, []);

  useEffect(() => {
    if (toastMessage) {
      const timer = setTimeout(() => setToastMessage(null), 3000);
      return () => clearTimeout(timer);
    }
  }, [toastMessage]);

  const fetchDatasets = async () => {
    try {
      const [brutRes, nettoyeRes] = await Promise.all([
        fetch(`${API_BASE}/api/datasets/bruts`),
        fetch(`${API_BASE}/api/datasets/nettoyes`)
      ]);
      setBrutDatasets(await brutRes.json());
      setNettoyeDatasets(await nettoyeRes.json());
    } catch (error) {
      console.error('Erreur:', error);
    }
  };

  const callAnalysis = async (type) => {
    if (!selectedId) {
      setToastMessage("Sélectionnez un dataset d'abord");
      return;
    }
    
    try {
      const res = await fetch(`${API_BASE}/api/datasets/analyze/${type}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset_id: selectedId, dataset_type: selectedTab })
      });
      const data = await res.json();
      setModalTitle(getTitle(type));
      setModalContent(data);
      setModalType(type);
      setShowModal(true);
    } catch (error) {
      setToastMessage("Erreur: " + error.message);
    }
  };

  const getTitle = (type) => {
    const titles = {
      'remove_features': '🔍 Affichage complet du dataset',
      'info': '📊 Types, valeurs manquantes & doublons',
      'stats': '📈 Statistiques descriptives',
      'target_distribution': '💰 Distribution des prix et kilométrage'
    };
    return titles[type] || 'Analyse';
  };

  const handleUpload = async () => {
    if (!droppedFile) return;
    setUploading(true);
    const formData = new FormData();
    formData.append('file', droppedFile);
    
    try {
      const res = await fetch(`${API_BASE}/api/datasets/upload`, { method: 'POST', body: formData });
      if (res.ok) {
        await fetchDatasets();
        setDroppedFile(null);
        setToastMessage("✅ Upload réussi !");
      } else {
        setToastMessage("❌ Erreur upload");
      }
    } catch (error) {
      setToastMessage("❌ Erreur connexion");
    }
    setUploading(false);
  };

  const handleClean = async () => {
    if (!selectedId) { setToastMessage("Sélectionnez un dataset"); return; }
    if (!saveName.trim()) { setToastMessage("Donnez un nom"); return; }
    
    setCleaning(true);
    const formData = new FormData();
    formData.append('dataset_id', selectedId);
    formData.append('dataset_type', selectedTab);
    formData.append('max_price', maxPrice);
    formData.append('new_name', saveName);
    
    try {
      const res = await fetch(`${API_BASE}/api/datasets/clean`, { method: 'POST', body: formData });
      const data = await res.json();
      if (res.ok) {
        await fetchDatasets();
        setActiveDataset({ id: data.id, name: data.name, rows: data.rows_final, maxPrice: maxPrice });
        setToastMessage(`✅ Nettoyé ! ${data.rows_before} → ${data.rows_final} lignes`);
        setSaveName('');
      } else {
        setToastMessage("❌ Erreur nettoyage");
      }
    } catch (error) {
      setToastMessage("❌ Erreur connexion");
    }
    setCleaning(false);
  };

  const currentDatasets = selectedTab === 'brut' ? brutDatasets : nettoyeDatasets;

  const Modal = () => {
    if (!showModal || !modalContent) return null;
    
    const renderContent = () => {
      if (modalType === 'remove_features' && modalContent.preview) {
        const allColumns = modalContent.all_columns || [];
        const previewRows = modalContent.preview || [];
        
        return (
          <div>
            <div style={modalStatsGrid}>
              <div style={modalStatCard}>📊 Dataset: {modalContent.dataset_name}</div>
              <div style={modalStatCard}>📐 Shape: {modalContent.shape?.[0]} × {modalContent.shape?.[1]}</div>
              <div style={modalStatCard}>📋 Colonnes: {modalContent.total_columns}</div>
              <div style={modalStatCard}>📄 Lignes: {modalContent.total_rows}</div>
            </div>
            
            <div style={modalSection}>
              <h4 style={modalSectionTitle}>📋 Toutes les colonnes du dataset</h4>
              <div style={modalTypeGrid}>
                {allColumns.map(col => (
                  <div key={col} style={modalTypeBadge}>
                    <code>{col}</code>
                  </div>
                ))}
              </div>
            </div>
            
            <div style={modalSection}>
              <h4 style={modalSectionTitle}>👁️ Aperçu des données (15 premières lignes)</h4>
              <div style={modalTableWrapper}>
                <table style={modalTable}>
                  <thead>
                    <tr>
                      <th style={modalTh}>#</th>
                      {allColumns.slice(0, 15).map(col => (
                        <th key={col} style={modalTh}>{col}</th>
                      ))}
                      {allColumns.length > 15 && <th style={modalTh}>...</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {previewRows.slice(0, 10).map((row, idx) => (
                      <tr key={idx}>
                        <td style={modalTd}><strong>{idx + 1}</strong></td>
                        {allColumns.slice(0, 15).map(col => (
                          <td key={col} style={modalTd}>
                            {String(row[col] ?? '-').slice(0, 30)}
                          </td>
                        ))}
                        {allColumns.length > 15 && <td style={modalTd}>...</td>}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            
            <div style={infoBox}>
              <strong>💡 Information:</strong> Cette analyse affiche toutes les colonnes sans aucune suppression.
              Pour supprimer les colonnes feature_X, utilisez l'option dans l'onglet "Nettoyage".
            </div>
          </div>
        );
      }
      
      if (modalType === 'info') {
        return (
          <div>
            <div style={modalStatsGrid}>
              <div style={modalStatCard}>📊 Lignes: {modalContent.rows}</div>
              <div style={modalStatCard}>📋 Colonnes: {modalContent.columns}</div>
              <div style={modalStatCard}>🔄 Doublons: {modalContent.duplicates}</div>
            </div>
            
            {modalContent.missing_values?.length > 0 && (
              <div style={modalSection}>
                <h4 style={modalSectionTitle}>📌 Valeurs manquantes</h4>
                <table style={modalSmallTable}>
                  <thead><tr><th>Colonne</th><th>Count</th><th>%</th></tr></thead>
                  <tbody>
                    {modalContent.missing_values.map(m => (
                      <tr key={m.column}><td>{m.column}</td><td>{m.count}</td>{m.pct}%</tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            
            <div style={modalSection}>
              <h4 style={modalSectionTitle}>📋 Types des colonnes (20 premières)</h4>
              <div style={modalTypeGrid}>
                {Object.entries(modalContent.dtypes || {}).slice(0, 20).map(([col, dtype]) => (
                  <div key={col} style={modalTypeBadge}><code>{col}</code>: {dtype}</div>
                ))}
              </div>
            </div>
          </div>
        );
      }
      
      if (modalType === 'stats' && modalContent.statistics) {
        const numericCols = Object.keys(modalContent.statistics);
        return (
          <div>
            <div style={modalStatsGrid}>
              <div style={modalStatCard}>📐 Shape: {modalContent.shape?.[0]} × {modalContent.shape?.[1]}</div>
              <div style={modalStatCard}>🔢 Colonnes numériques: {numericCols.length}</div>
            </div>
            <div style={modalTableWrapper}>
              <table style={modalTable}>
                <thead>
                  <tr>
                    <th style={modalTh}>Statistique</th>
                    {numericCols.slice(0, 8).map(col => (
                      <th key={col} style={modalTh}>{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {['min', 'max', 'mean', 'median', 'std'].map(stat => (
                    <tr key={stat}>
                      <td style={modalTd}><strong>{stat}</strong></td>
                      {numericCols.slice(0, 8).map(col => (
                        <td key={col} style={modalTd}>
                          {modalContent.statistics[col]?.[stat] ?? '-'}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        );
      }
      
      if (modalType === 'target_distribution') {
        if (modalContent.error) {
          return <div style={{ color: '#ef4444' }}>⚠️ {modalContent.error}</div>;
        }
        
        const priceLabels = modalContent.bins?.slice(0, -1).map((b, i) => 
          `${Math.round(b)}-${Math.round(modalContent.bins[i+1])}`
        ) || [];
        
        const priceChartData = {
          labels: priceLabels,
          datasets: [{
            label: 'Distribution des prix (USD)',
            data: modalContent.histogram || [],
            backgroundColor: 'rgba(59, 130, 246, 0.7)',
            borderColor: 'rgba(59, 130, 246, 1)',
            borderWidth: 1,
            borderRadius: 4,
          }]
        };
        
        const priceOptions = {
          responsive: true,
          maintainAspectRatio: true,
          plugins: {
            legend: { position: 'top', labels: { color: '#e2e8f0' } },
            tooltip: { callbacks: { label: (ctx) => `${ctx.raw} véhicules` } }
          },
          scales: {
            x: { title: { display: true, text: 'Prix (USD)', color: '#94a3b8' }, ticks: { color: '#94a3b8', maxRotation: 45, minRotation: 45 } },
            y: { title: { display: true, text: 'Nombre de véhicules', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, beginAtZero: true }
          }
        };
        
        let hasOdometer = false;
        let odometerChartData = null;
        
        if (modalContent.odometer_histogram && modalContent.odometer_histogram.length > 0) {
          hasOdometer = true;
          const odometerLabels = modalContent.odometer_bins?.slice(0, -1).map((b, i) => 
            `${Math.round(b/1000)}k-${Math.round(modalContent.odometer_bins[i+1]/1000)}k`
          ) || [];
          
          odometerChartData = {
            labels: odometerLabels,
            datasets: [{
              label: 'Distribution du kilométrage',
              data: modalContent.odometer_histogram || [],
              backgroundColor: 'rgba(16, 185, 129, 0.7)',
              borderColor: 'rgba(16, 185, 129, 1)',
              borderWidth: 1,
              borderRadius: 4,
            }]
          };
        }
        
        const odometerOptions = {
          responsive: true,
          maintainAspectRatio: true,
          plugins: {
            legend: { position: 'top', labels: { color: '#e2e8f0' } },
            tooltip: { callbacks: { label: (ctx) => `${ctx.raw} véhicules` } }
          },
          scales: {
            x: { title: { display: true, text: 'Kilométrage', color: '#94a3b8' }, ticks: { color: '#94a3b8', maxRotation: 45, minRotation: 45 } },
            y: { title: { display: true, text: 'Nombre de véhicules', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, beginAtZero: true }
          }
        };
        
        return (
          <div>
            <div style={modalStatsGrid}>
              <div style={modalStatCard}>📊 Count: {modalContent.count}</div>
              <div style={modalStatCard}>💰 Min: ${modalContent.min?.toFixed(0)}</div>
              <div style={modalStatCard}>💰 Max: ${modalContent.max?.toFixed(0)}</div>
              <div style={modalStatCard}>📈 Mean: ${modalContent.mean?.toFixed(0)}</div>
              <div style={modalStatCard}>📊 Median: ${modalContent.median?.toFixed(0)}</div>
              <div style={modalStatCard}>📉 Std: ${modalContent.std?.toFixed(0)}</div>
            </div>
            
            <div style={modalStatsGrid}>
              <div style={modalStatCard}>25%: ${modalContent.percentiles?.["25%"]?.toFixed(0)}</div>
              <div style={modalStatCard}>50%: ${modalContent.percentiles?.["50%"]?.toFixed(0)}</div>
              <div style={modalStatCard}>75%: ${modalContent.percentiles?.["75%"]?.toFixed(0)}</div>
              <div style={modalStatCard}>90%: ${modalContent.percentiles?.["90%"]?.toFixed(0)}</div>
              <div style={modalStatCard}>95%: ${modalContent.percentiles?.["95%"]?.toFixed(0)}</div>
            </div>
            
            <div style={{ marginTop: 24, padding: 16, background: '#0f172a', borderRadius: 12 }}>
              <h4 style={{ margin: '0 0 16px 0', color: '#e2e8f0', fontSize: 14 }}>📊 Distribution des prix (USD)</h4>
              <div style={{ height: 350 }}><Bar data={priceChartData} options={priceOptions} /></div>
            </div>
            
            {hasOdometer && odometerChartData && (
              <div style={{ marginTop: 24, padding: 16, background: '#0f172a', borderRadius: 12 }}>
                <h4 style={{ margin: '0 0 16px 0', color: '#e2e8f0', fontSize: 14 }}>📊 Distribution du kilométrage</h4>
                <div style={{ height: 350 }}><Bar data={odometerChartData} options={odometerOptions} /></div>
              </div>
            )}
          </div>
        );
      }
      
      return <pre style={modalPre}>{JSON.stringify(modalContent, null, 2)}</pre>;
    };
    
    return (
      <div style={modalOverlay} onClick={() => setShowModal(false)}>
        <div style={{...modalStyle, width: 1000}} onClick={e => e.stopPropagation()}>
          <div style={modalHeader}>
            <h3 style={{ margin: 0 }}>{modalTitle}</h3>
            <button onClick={() => setShowModal(false)} style={closeBtn}>✕</button>
          </div>
          <div style={modalBody}>{renderContent()}</div>
        </div>
      </div>
    );
  };

  const Toast = () => {
    if (!toastMessage) return null;
    return <div style={toastStyle}>{toastMessage}</div>;
  };

  return (
    <div style={container}>
      <Toast />
      <Modal />
      
      <h2 style={title}>📁 Gestion des Datasets</h2>
      
      <div style={tabBar}>
        <button onClick={() => { setSelectedTab('brut'); setSelectedId(null); }} 
          style={{ ...tab, ...(selectedTab === 'brut' ? tabActive : {}) }}>
          📂 Bruts ({brutDatasets.length})
        </button>
        <button onClick={() => { setSelectedTab('nettoye'); setSelectedId(null); }} 
          style={{ ...tab, ...(selectedTab === 'nettoye' ? tabActive : {}) }}>
          ✨ Nettoyés ({nettoyeDatasets.length})
        </button>
      </div>

      <div style={twoColumns}>
        <div style={card}>
          <div style={cardTitle}>📋 Datasets</div>
          <div style={listContainer}>
            {currentDatasets.map(ds => (
              <div key={ds.id} onClick={() => { setSelectedId(ds.id); setSaveName(ds.name); }}
                style={{ ...listItem, ...(selectedId === ds.id ? listItemActive : {}) }}>
                <span>📄</span>
                <div style={{ flex: 1 }}>
                  <div style={{ fontWeight: 500 }}>{ds.name}</div>
                  <div style={{ fontSize: 11, color: '#64748b' }}>{ds.rows} lignes · {ds.columns} cols</div>
                </div>
                {selectedId === ds.id && <span>✓</span>}
              </div>
            ))}
          </div>

          {selectedTab === 'brut' && (
            <div style={uploadArea}>
              <div style={divider}></div>
              <div
                style={{ ...dropZone, ...(dragging ? dropZoneActive : {}) }}
                onDragOver={e => { e.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={e => { e.preventDefault(); setDragging(false); setDroppedFile(e.dataTransfer.files[0]); }}
                onClick={() => fileRef.current?.click()}
              >
                <input ref={fileRef} type="file" accept=".csv" onChange={e => setDroppedFile(e.target.files[0])} style={{ display: 'none' }} />
                {droppedFile ? <div>✅ {droppedFile.name}</div> : <div>📂 Glissez un CSV ou cliquez</div>}
              </div>
              <button onClick={handleUpload} disabled={!droppedFile || uploading} style={uploadBtn}>
                {uploading ? 'Upload...' : '💾 Sauvegarder'}
              </button>
            </div>
          )}
        </div>

        <div style={rightPanel}>
          <div style={card}>
            <div style={cardTitle}>🔍 Analyses</div>
            <div style={btnGrid}>
              <button onClick={() => callAnalysis('remove_features')} style={analysisBtn} disabled={!selectedId}>🔍 Affichage Dataset</button>
              <button onClick={() => callAnalysis('info')} style={analysisBtn} disabled={!selectedId}>📊 Info & Missing</button>
              <button onClick={() => callAnalysis('stats')} style={analysisBtn} disabled={!selectedId}>📈 Statistiques</button>
              <button onClick={() => callAnalysis('target_distribution')} style={analysisBtn} disabled={!selectedId}>💰 Distribution</button>
            </div>
          </div>

          <div style={card}>
            <div style={cardTitle}>🧼 Nettoyage</div>
            <div style={formGroup}>
              <label style={labelStyle}>Prix max (price_usd ≤)</label>
              <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
                <input type="range" min={0} max={50000} step={1000} value={maxPrice} onChange={e => setMaxPrice(Number(e.target.value))} style={{ flex: 1 }} />
                <span style={{ fontFamily: 'monospace', color: '#3b82f6' }}>${maxPrice.toLocaleString()}</span>
              </div>
            </div>
            <div style={formGroup}>
              <label style={labelStyle}>Nom du dataset nettoyé</label>
              <input type="text" value={saveName} onChange={e => setSaveName(e.target.value)} style={inputStyle} placeholder="ex: voitures_nettoyees" />
            </div>
            <button onClick={handleClean} disabled={!selectedId || !saveName || cleaning} style={cleanBtn}>
              {cleaning ? 'Nettoyage...' : '🧼 Nettoyer et sauvegarder'}
            </button>
          </div>

          {activeDataset && (
            <div style={{ ...card, borderColor: '#10b981' }}>
              <div style={cardTitle}>📌 Actif</div>
              <div><strong>{activeDataset.name}</strong></div>
              {activeDataset.rows && <div style={{ fontSize: 12, color: '#64748b' }}>{activeDataset.rows} lignes</div>}
              {activeDataset.maxPrice && <div style={{ fontSize: 12, color: '#64748b' }}>Seuil: ${activeDataset.maxPrice.toLocaleString()}</div>}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// Styles
const container = { padding: 20, maxWidth: 1400, margin: '0 auto' };
const title = { fontSize: 24, fontWeight: 600, marginBottom: 20, color: '#e2e8f0' };
const tabBar = { display: 'flex', gap: 12, marginBottom: 20, borderBottom: '1px solid #334155', paddingBottom: 12 };
const tab = { padding: '8px 20px', background: 'transparent', border: 'none', color: '#94a3b8', cursor: 'pointer', borderRadius: 8 };
const tabActive = { background: '#3b82f6', color: 'white' };
const twoColumns = { display: 'grid', gridTemplateColumns: '1fr 380px', gap: 24 };
const card = { background: '#1e293b', borderRadius: 12, border: '1px solid #334155', overflow: 'hidden' };
const cardTitle = { padding: '16px 20px 8px 20px', fontSize: 12, fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase' };
const listContainer = { maxHeight: 400, overflowY: 'auto', padding: '0 12px 12px 12px' };
const listItem = { display: 'flex', alignItems: 'center', gap: 12, padding: 12, borderRadius: 8, cursor: 'pointer', marginBottom: 8, background: '#0f172a', border: '1px solid #334155' };
const listItemActive = { borderColor: '#3b82f6', background: '#1e3a5f' };
const uploadArea = { padding: '16px 20px 20px', borderTop: '1px solid #334155' };
const divider = { height: 1, background: '#334155', margin: '0 -20px 16px -20px' };
const dropZone = { border: '2px dashed #334155', borderRadius: 8, padding: 20, textAlign: 'center', cursor: 'pointer', marginBottom: 12, background: '#0f172a' };
const dropZoneActive = { borderColor: '#3b82f6', background: '#1e3a5f' };
const uploadBtn = { width: '100%', padding: 10, background: '#3b82f6', border: 'none', borderRadius: 8, color: 'white', cursor: 'pointer' };
const rightPanel = { display: 'flex', flexDirection: 'column', gap: 20 };
const btnGrid = { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, padding: '8px 20px 20px' };
const analysisBtn = { padding: 12, background: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#e2e8f0', cursor: 'pointer' };
const formGroup = { padding: '8px 20px' };
const labelStyle = { display: 'block', fontSize: 12, fontWeight: 500, color: '#94a3b8', marginBottom: 8 };
const inputStyle = { width: '100%', padding: 10, background: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#e2e8f0', outline: 'none' };
const cleanBtn = { width: 'calc(100% - 40px)', margin: '8px 20px 20px', padding: 12, background: '#10b981', border: 'none', borderRadius: 8, color: 'white', cursor: 'pointer' };

// Modal styles
const modalOverlay = { position: 'fixed', top: 0, left: 0, right: 0, bottom: 0, background: 'rgba(0,0,0,0.85)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 1000 };
const modalStyle = { background: '#1e293b', borderRadius: 16, maxWidth: '95vw', maxHeight: '85vh', display: 'flex', flexDirection: 'column', border: '1px solid #334155' };
const modalHeader = { display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '16px 24px', borderBottom: '1px solid #334155' };
const closeBtn = { background: 'transparent', border: 'none', fontSize: 24, cursor: 'pointer', color: '#94a3b8' };
const modalBody = { padding: 24, overflow: 'auto', flex: 1 };
const modalStatsGrid = { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 12, marginBottom: 20 };
const modalStatCard = { padding: 12, background: '#0f172a', borderRadius: 8, fontSize: 13, color: '#e2e8f0' };
const modalTableWrapper = { overflowX: 'auto', marginTop: 16 };
const modalTable = { width: '100%', borderCollapse: 'collapse', fontSize: 12, minWidth: 500 };
const modalTh = { padding: 10, textAlign: 'left', background: '#0f172a', border: '1px solid #334155', color: '#94a3b8', fontWeight: 600, position: 'sticky', top: 0 };
const modalTd = { padding: '8px 10px', border: '1px solid #334155', color: '#e2e8f0' };
const modalSmallTable = { width: '100%', borderCollapse: 'collapse', fontSize: 12, marginTop: 8 };
const modalSection = { marginTop: 20 };
const modalSectionTitle = { fontSize: 14, fontWeight: 600, color: '#e2e8f0', marginBottom: 12 };
const modalTypeGrid = { display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 8, maxHeight: 200, overflowY: 'auto' };
const modalTypeBadge = { padding: '4px 10px', background: '#0f172a', borderRadius: 6, fontSize: 11, fontFamily: 'monospace', color: '#e2e8f0' };
const modalPre = { fontSize: 12, fontFamily: 'monospace', whiteSpace: 'pre-wrap', background: '#0f172a', padding: 16, borderRadius: 8, overflow: 'auto', maxHeight: 500 };
const infoBox = { marginTop: 20, padding: 12, background: '#0f172a', borderRadius: 8, fontSize: 12, color: '#94a3b8', borderLeft: '3px solid #3b82f6' };
const toastStyle = { position: 'fixed', bottom: 20, right: 20, background: '#1e293b', color: '#e2e8f0', padding: '12px 24px', borderRadius: 8, border: '1px solid #3b82f6', zIndex: 2000, boxShadow: '0 4px 12px rgba(0,0,0,0.3)' };