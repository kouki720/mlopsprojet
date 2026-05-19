// src/components/DatasetVisualization.jsx
import { useState, useEffect } from 'react';

export default function DatasetVisualization() {
  const [withOutliersDatasets, setWithOutliersDatasets] = useState([]);
  const [withoutOutliersDatasets, setWithoutOutliersDatasets] = useState([]);
  const [pretrainedWithOutliers, setPretrainedWithOutliers] = useState([]);
  const [pretrainedWithoutOutliers, setPretrainedWithoutOutliers] = useState([]);
  const [selectedTab, setSelectedTab] = useState('source');
  const [selectedWithOutliers, setSelectedWithOutliers] = useState(null);
  const [selectedWithoutOutliers, setSelectedWithoutOutliers] = useState(null);
  const [selectedPretrained, setSelectedPretrained] = useState(null);
  const [selectedPretrainedType, setSelectedPretrainedType] = useState(null);
  const [splitRatio, setSplitRatio] = useState(20);
  const [saveName, setSaveName] = useState('');
  const [targetColumn, setTargetColumn] = useState('price_usd');
  const [loading, setLoading] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [toastMessage, setToastMessage] = useState(null);
  const [showCorrelationModal, setShowCorrelationModal] = useState(false);
  const [correlationData, setCorrelationData] = useState(null);
  const [modalTitle, setModalTitle] = useState('');
  const [activeStep, setActiveStep] = useState('selection');

  const API_BASE = 'http://localhost:8000';

  useEffect(() => {
    fetchAllDatasets();
  }, []);

  useEffect(() => {
    if (toastMessage) {
      const timer = setTimeout(() => setToastMessage(null), 3000);
      return () => clearTimeout(timer);
    }
  }, [toastMessage]);

  const fetchAllDatasets = async () => {
    setLoading(true);
    try {
      const [withRes, withoutRes, pretrainedWithRes, pretrainedWithoutRes] = await Promise.all([
        fetch(`${API_BASE}/api/cleaning/with_outliers`),
        fetch(`${API_BASE}/api/cleaning/without_outliers`),
        fetch(`${API_BASE}/api/visualization/pretrained/with_outliers`),
        fetch(`${API_BASE}/api/visualization/pretrained/without_outliers`)
      ]);
      setWithOutliersDatasets(await withRes.json());
      setWithoutOutliersDatasets(await withoutRes.json());
      setPretrainedWithOutliers(await pretrainedWithRes.json());
      setPretrainedWithoutOutliers(await pretrainedWithoutRes.json());
    } catch (error) {
      setToastMessage("Erreur chargement: " + error.message);
    }
    setLoading(false);
  };

  const handleProcessAndEncode = async () => {
    if (!selectedWithOutliers && !selectedWithoutOutliers) {
      setToastMessage("Sélectionnez au moins un dataset");
      return;
    }
    if (!saveName.trim()) {
      setToastMessage("Donnez un nom pour les datasets prétraités");
      return;
    }

    setProcessing(true);
    setActiveStep('processing');

    try {
      const datasetsToProcess = [];
      if (selectedWithOutliers) {
        datasetsToProcess.push({
          id: selectedWithOutliers.id,
          name: selectedWithOutliers.name,
          type: 'with_outliers'
        });
      }
      if (selectedWithoutOutliers) {
        datasetsToProcess.push({
          id: selectedWithoutOutliers.id,
          name: selectedWithoutOutliers.name,
          type: 'without_outliers'
        });
      }

      for (const ds of datasetsToProcess) {
        await fetch(`${API_BASE}/api/visualization/encode`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            dataset_id: ds.id,
            dataset_type: ds.type,
            split_ratio: splitRatio,
            save_name: `${saveName}_${ds.type}`,
            target_col: targetColumn
          })
        });
      }

      await fetchAllDatasets();
      setToastMessage(`✅ Prétraitement terminé !`);
      setActiveStep('done');
      setSelectedTab('pretrained');
      
    } catch (error) {
      setToastMessage("Erreur: " + error.message);
    } finally {
      setProcessing(false);
    }
  };

  const handleTopFeatures = async () => {
    let datasetId, datasetType;
    
    if (selectedTab === 'pretrained' && selectedPretrained) {
      datasetId = selectedPretrained.id;
      datasetType = selectedPretrainedType;
    } else if (selectedTab === 'source' && (selectedWithOutliers || selectedWithoutOutliers)) {
      datasetId = selectedWithOutliers?.id || selectedWithoutOutliers?.id;
      datasetType = selectedWithOutliers ? 'with_outliers' : 'without_outliers';
    } else {
      setToastMessage("Sélectionnez un dataset d'abord");
      return;
    }

    setLoading(true);
    setModalTitle(`📊 Top Features corrélées - ${datasetId}`);
    
    try {
      const res = await fetch(`${API_BASE}/api/visualization/generate/top_features`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: datasetId,
          dataset_type: datasetType,
          target_col: targetColumn
        })
      });
      const data = await res.json();
      
      if (data.error) {
        setToastMessage(data.error);
      } else {
        setCorrelationData(data);
        setShowCorrelationModal(true);
      }
    } catch (error) {
      setToastMessage("Erreur: " + error.message);
    }
    setLoading(false);
  };

  const handleGenerateVisualizations = async (type) => {
    let datasetId, datasetType;
    
    if (selectedTab === 'pretrained' && selectedPretrained) {
      datasetId = selectedPretrained.id;
      datasetType = selectedPretrainedType;
    } else if (selectedTab === 'source' && (selectedWithOutliers || selectedWithoutOutliers)) {
      datasetId = selectedWithOutliers?.id || selectedWithoutOutliers?.id;
      datasetType = selectedWithOutliers ? 'with_outliers' : 'without_outliers';
    } else {
      setToastMessage("Sélectionnez un dataset d'abord");
      return;
    }

    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/visualization/generate/${type}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: datasetId,
          dataset_type: datasetType
        })
      });
      const data = await res.json();
      
      if (data.image) {
        const win = window.open();
        win.document.write(`<img src="${data.image}" style="max-width:100%"/>`);
      } else {
        setToastMessage(`Visualisation ${type} générée`);
      }
    } catch (error) {
      setToastMessage("Erreur: " + error.message);
    }
    setLoading(false);
  };

  const CorrelationModal = () => {
    if (!showCorrelationModal || !correlationData) return null;

    const correlations = correlationData.top_correlations || [];
    const hasCorrelations = correlations.length > 0;
    
    return (
      <div style={modalOverlay} onClick={() => setShowCorrelationModal(false)}>
        <div style={{...modalStyle, width: 900}} onClick={e => e.stopPropagation()}>
          <div style={modalHeader}>
            <h3>{modalTitle}</h3>
            <button onClick={() => setShowCorrelationModal(false)} style={closeBtn}>✕</button>
          </div>
          <div style={modalBody}>
            {/* Statistiques du dataset */}
            <div style={statsGrid}>
              <div style={statCard}>
                <strong>📊 Dataset:</strong> {correlationData.dataset_name || '-'}
              </div>
              <div style={statCard}>
                <strong>🎯 Target:</strong> {correlationData.target_column || 'price_usd'}
              </div>
              <div style={statCard}>
                <strong>📐 Total rows:</strong> {correlationData.total_rows?.toLocaleString() || '-'}
              </div>
              <div style={statCard}>
                <strong>📋 Total columns:</strong> {correlationData.total_columns || '-'}
              </div>
            </div>
            
            {/* Train/Test shapes */}
            {(correlationData.train_shape || correlationData.test_shape) && (
              <div style={statsGrid}>
                {correlationData.train_shape && correlationData.train_shape[0] && (
                  <div style={statCard}>
                    <strong>🚂 Train shape:</strong> {correlationData.train_shape[0]} × {correlationData.train_shape[1]}
                  </div>
                )}
                {correlationData.test_shape && correlationData.test_shape[0] && (
                  <div style={statCard}>
                    <strong>🧪 Test shape:</strong> {correlationData.test_shape[0]} × {correlationData.test_shape[1]}
                  </div>
                )}
              </div>
            )}
            
            {/* Message si pas de corrélations */}
            {!hasCorrelations && (
              <div style={infoBox}>
                <strong>⚠️ Aucune corrélation calculée</strong>
                <div style={{ marginTop: 8 }}>
                  {correlationData.message || "Pas assez de colonnes numériques pour calculer les corrélations."}
                </div>
              </div>
            )}
            
            {/* Tableau des corrélations */}
            {hasCorrelations && (
              <div style={section}>
                <h4 style={sectionTitle}>
                  🔗 Top corrélations avec {correlationData.target_column || 'price_usd'}
                </h4>
                <div style={tableWrapper}>
                  <table style={table}>
                    <thead>
                      <tr>
                        <th style={th}>#</th>
                        <th style={th}>Feature</th>
                        <th style={th}>Corrélation</th>
                        <th style={th}>Intensité</th>
                      </tr>
                    </thead>
                    <tbody>
                      {correlations.map(([feature, corr], idx) => {
                        const absCorr = Math.abs(corr);
                        let intensity = '';
                        let intensityColor = '';
                        if (absCorr > 0.7) {
                          intensity = 'Très forte';
                          intensityColor = '#8b5cf6';
                        } else if (absCorr > 0.5) {
                          intensity = 'Forte';
                          intensityColor = '#10b981';
                        } else if (absCorr > 0.3) {
                          intensity = 'Modérée';
                          intensityColor = '#f59e0b';
                        } else if (absCorr > 0.1) {
                          intensity = 'Faible';
                          intensityColor = '#94a3b8';
                        } else {
                          intensity = 'Très faible';
                          intensityColor = '#64748b';
                        }
                        const color = corr > 0 ? '#10b981' : '#ef4444';
                        const barWidth = Math.min(100, absCorr * 100);
                        
                        return (
                          <tr key={idx}>
                            <td style={td}>{idx + 1}.</td>
                            <td style={td}>
                              <code style={{ fontSize: 12 }}>{feature}</code>
                            </td>
                            <td style={{...td, color, fontWeight: absCorr > 0.3 ? 'bold' : 'normal'}}>
                              {corr > 0 ? '+' : ''}{corr.toFixed(4)}
                            </td>
                            <td style={td}>
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                                <div style={{ 
                                  background: '#334155', 
                                  borderRadius: 4, 
                                  height: 8, 
                                  width: 100,
                                  overflow: 'hidden'
                                }}>
                                  <div style={{ 
                                    background: color, 
                                    borderRadius: 4, 
                                    height: '100%', 
                                    width: `${barWidth}%`
                                  }} />
                                </div>
                                <span style={{ fontSize: 11, color: intensityColor }}>
                                  {intensity}
                                </span>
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
            
            {/* Légende */}
            <div style={infoBox}>
              <strong>💡 Interprétation des corrélations:</strong>
              <ul style={{ margin: '8px 0 0 20px', fontSize: 13 }}>
                <li><span style={{ color: '#10b981' }}>Positive (+) →</span> Quand la feature augmente, la target augmente</li>
                <li><span style={{ color: '#ef4444' }}>Négative (-) →</span> Quand la feature augmente, la target diminue</li>
                <li><strong>|corrélation| &gt; 0.7</strong> → Très forte corrélation</li>
                <li><strong>|corrélation| &gt; 0.5</strong> → Forte corrélation</li>
                <li><strong>|corrélation| &gt; 0.3</strong> → Corrélation modérée</li>
                <li><strong>|corrélation| &lt; 0.3</strong> → Faible corrélation</li>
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

  const StepIndicator = () => {
    const steps = [
      { id: 'selection', label: '📁 Sélection' },
      { id: 'split', label: '⚙️ Split & Encode' },
      { id: 'save', label: '💾 Sauvegarde' }
    ];
    
    return (
      <div style={stepContainer}>
        {steps.map((step, idx) => (
          <div key={step.id} style={stepItem}>
            <div style={{ ...stepCircle, ...(activeStep === step.id || (activeStep === 'processing' && steps.findIndex(s => s.id === step.id) < 2) ? stepCircleActive : {}) }}>
              {idx + 1}
            </div>
            <div style={{ ...stepLabel, ...(activeStep === step.id ? stepLabelActive : {}) }}>{step.label}</div>
            {idx < steps.length - 1 && <div style={stepLine} />}
          </div>
        ))}
      </div>
    );
  };

  return (
    <div style={container}>
      <Toast />
      <CorrelationModal />
      
      <h2 style={title}>📊 Visualisation & Prétraitement des Données</h2>
      <p style={subtitle}>Sélectionnez des datasets, choisissez le split ratio, et générez des visualisations</p>
      
      <StepIndicator />
      
      {/* Tabs */}
      <div style={tabBar}>
        <button onClick={() => { setSelectedTab('source'); setSelectedPretrained(null); }} 
          style={{ ...tab, ...(selectedTab === 'source' ? tabActive : {}) }}>
          📂 Datasets Source
        </button>
        <button onClick={() => { setSelectedTab('pretrained'); setSelectedWithOutliers(null); setSelectedWithoutOutliers(null); }} 
          style={{ ...tab, ...(selectedTab === 'pretrained' ? tabActive : {}) }}>
          🔧 Datasets Prétraités
        </button>
      </div>
      
      {selectedTab === 'source' ? (
        <>
          <div style={twoColumns}>
            <div style={card}>
              <div style={cardTitle}>⚠️ Datasets AVEC Outliers</div>
              <div style={listContainer}>
                {withOutliersDatasets.map(ds => (
                  <div key={ds.id} onClick={() => setSelectedWithOutliers(selectedWithOutliers?.id === ds.id ? null : ds)}
                    style={{ ...listItem, ...(selectedWithOutliers?.id === ds.id ? listItemActive : {}) }}>
                    <span>📄</span>
                    <div style={{ flex: 1 }}>
                      <div style={{ fontWeight: 500 }}>{ds.name}</div>
                      <div style={{ fontSize: 11, color: '#64748b' }}>{ds.rows} lignes · {ds.columns} colonnes</div>
                    </div>
                    {selectedWithOutliers?.id === ds.id && <span>✓</span>}
                  </div>
                ))}
                {withOutliersDatasets.length === 0 && <div style={emptyState}>Aucun dataset avec outliers</div>}
              </div>
            </div>
            
            <div style={card}>
              <div style={cardTitle}>✅ Datasets SANS Outliers</div>
              <div style={listContainer}>
                {withoutOutliersDatasets.map(ds => (
                  <div key={ds.id} onClick={() => setSelectedWithoutOutliers(selectedWithoutOutliers?.id === ds.id ? null : ds)}
                    style={{ ...listItem, ...(selectedWithoutOutliers?.id === ds.id ? listItemActive : {}) }}>
                    <span>📄</span>
                    <div style={{ flex: 1 }}>
                      <div style={{ fontWeight: 500 }}>{ds.name}</div>
                      <div style={{ fontSize: 11, color: '#64748b' }}>{ds.rows} lignes · {ds.columns} colonnes</div>
                    </div>
                    {selectedWithoutOutliers?.id === ds.id && <span>✓</span>}
                  </div>
                ))}
                {withoutOutliersDatasets.length === 0 && <div style={emptyState}>Aucun dataset sans outliers</div>}
              </div>
            </div>
          </div>
          
          <div style={controlsCard}>
            <div style={controlsGrid}>
              <div style={controlGroup}>
                <label style={label}>⚙️ Split Ratio (Train/Test)</label>
                <div style={splitControl}>
                  <input type="range" min={10} max={40} step={5} value={splitRatio} onChange={e => setSplitRatio(Number(e.target.value))} style={{ flex: 1 }} />
                  <span style={splitValue}>Train: {100 - splitRatio}% / Test: {splitRatio}%</span>
                </div>
              </div>
              <div style={controlGroup}>
                <label style={label}>🎯 Variable cible</label>
                <div style={targetButtons}>
                  <button onClick={() => setTargetColumn('price_usd')} style={{ ...targetBtn, ...(targetColumn === 'price_usd' ? targetBtnActive : {}) }}>
                    price_usd
                  </button>
                  <button onClick={() => setTargetColumn('log_price')} style={{ ...targetBtn, ...(targetColumn === 'log_price' ? targetBtnActive : {}) }}>
                    log_price
                  </button>
                </div>
              </div>
              <div style={controlGroup}>
                <label style={label}>💾 Nom des datasets prétraités</label>
                <input type="text" value={saveName} onChange={e => setSaveName(e.target.value)} style={inputStyle} placeholder="ex: voitures_pretraitees" />
              </div>
            </div>
            <button onClick={handleProcessAndEncode} disabled={(!selectedWithOutliers && !selectedWithoutOutliers) || !saveName.trim() || processing}
              style={{ ...processBtn, opacity: (selectedWithOutliers || selectedWithoutOutliers) && saveName.trim() && !processing ? 1 : 0.5 }}>
              {processing ? '⏳ Prétraitement...' : '🚀 Prétraiter et sauvegarder'}
            </button>
          </div>
        </>
      ) : (
        <div style={twoColumns}>
          <div style={card}>
            <div style={cardTitle}>🔧 Datasets Prétraités (Avec Outliers)</div>
            <div style={listContainer}>
              {pretrainedWithOutliers.map(ds => (
                <div key={ds.id} onClick={() => { setSelectedPretrained(ds); setSelectedPretrainedType('pretrained_with_outliers'); }}
                  style={{ ...listItem, ...(selectedPretrained?.id === ds.id ? listItemActive : {}) }}>
                  <span>🔧</span>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontWeight: 500 }}>{ds.name}</div>
                    <div style={{ fontSize: 11, color: '#64748b' }}>{ds.rows} lignes · {ds.columns} colonnes</div>
                  </div>
                  {selectedPretrained?.id === ds.id && <span>✓</span>}
                </div>
              ))}
              {pretrainedWithOutliers.length === 0 && <div style={emptyState}>Aucun dataset prétraité</div>}
            </div>
          </div>
          
          <div style={card}>
            <div style={cardTitle}>🔧 Datasets Prétraités (Sans Outliers)</div>
            <div style={listContainer}>
              {pretrainedWithoutOutliers.map(ds => (
                <div key={ds.id} onClick={() => { setSelectedPretrained(ds); setSelectedPretrainedType('pretrained_without_outliers'); }}
                  style={{ ...listItem, ...(selectedPretrained?.id === ds.id ? listItemActive : {}) }}>
                  <span>🔧</span>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontWeight: 500 }}>{ds.name}</div>
                    <div style={{ fontSize: 11, color: '#64748b' }}>{ds.rows} lignes · {ds.columns} colonnes</div>
                  </div>
                  {selectedPretrained?.id === ds.id && <span>✓</span>}
                </div>
              ))}
              {pretrainedWithoutOutliers.length === 0 && <div style={emptyState}>Aucun dataset prétraité</div>}
            </div>
          </div>
        </div>
      )}
      
      {/* Visualisations */}
      <div style={vizSection}>
        <div style={cardTitle}>📈 Générer des visualisations</div>
        <div style={vizGrid}>
          <button onClick={() => handleGenerateVisualizations('histograms')} style={vizBtn} disabled={!selectedPretrained && !selectedWithOutliers && !selectedWithoutOutliers}>
            📊 Histogrammes
          </button>
          <button onClick={() => handleGenerateVisualizations('boxplots')} style={vizBtn} disabled={!selectedPretrained && !selectedWithOutliers && !selectedWithoutOutliers}>
            📦 Box Plots
          </button>
          <button onClick={() => handleGenerateVisualizations('correlation')} style={vizBtn} disabled={!selectedPretrained && !selectedWithOutliers && !selectedWithoutOutliers}>
            🔥 Matrice de corrélation
          </button>
          <button onClick={handleTopFeatures} style={{...vizBtn, background: '#3b82f6', borderColor: '#3b82f6', color: 'white'}} disabled={!selectedPretrained && !selectedWithOutliers && !selectedWithoutOutliers}>
            ⭐ Top Features corrélées
          </button>
        </div>
      </div>
      
      {/* Résumé sélection */}
      {(selectedWithOutliers || selectedWithoutOutliers || selectedPretrained) && (
        <div style={summaryCard}>
          <div style={cardTitle}>📋 Résumé de la sélection</div>
          <div style={summaryGrid}>
            {selectedWithOutliers && (
              <div style={summaryItem}>
                <span>⚠️ Avec outliers:</span>
                <strong>{selectedWithOutliers.name}</strong>
                <span style={{ fontSize: 11, color: '#64748b' }}>{selectedWithOutliers.rows} lignes</span>
              </div>
            )}
            {selectedWithoutOutliers && (
              <div style={summaryItem}>
                <span>✅ Sans outliers:</span>
                <strong>{selectedWithoutOutliers.name}</strong>
                <span style={{ fontSize: 11, color: '#64748b' }}>{selectedWithoutOutliers.rows} lignes</span>
              </div>
            )}
            {selectedPretrained && (
              <div style={summaryItem}>
                <span>🔧 Prétraité:</span>
                <strong>{selectedPretrained.name}</strong>
                <span style={{ fontSize: 11, color: '#64748b' }}>{selectedPretrained.rows} lignes</span>
              </div>
            )}
            {selectedTab === 'source' && (
              <div style={summaryItem}>
                <span>⚙️ Split:</span>
                <strong>Train {100 - splitRatio}% / Test {splitRatio}%</strong>
              </div>
            )}
            {selectedTab === 'source' && (
              <div style={summaryItem}>
                <span>🎯 Target:</span>
                <strong>{targetColumn}</strong>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// Styles
const container = { padding: 20, maxWidth: 1400, margin: '0 auto' };
const title = { fontSize: 24, fontWeight: 600, marginBottom: 8, color: '#e2e8f0' };
const subtitle = { fontSize: 14, color: '#94a3b8', marginBottom: 24 };

const stepContainer = { display: 'flex', justifyContent: 'space-between', marginBottom: 30, padding: '0 20px' };
const stepItem = { display: 'flex', alignItems: 'center', flex: 1, position: 'relative' };
const stepCircle = { width: 32, height: 32, borderRadius: 16, background: '#334155', display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#94a3b8', fontWeight: 600, zIndex: 2 };
const stepCircleActive = { background: '#3b82f6', color: 'white' };
const stepLabel = { marginLeft: 8, fontSize: 12, color: '#64748b' };
const stepLabelActive = { color: '#e2e8f0', fontWeight: 500 };
const stepLine = { flex: 1, height: 2, background: '#334155', margin: '0 10px' };

const tabBar = { display: 'flex', gap: 12, marginBottom: 20, borderBottom: '1px solid #334155', paddingBottom: 12 };
const tab = { padding: '8px 20px', background: 'transparent', border: 'none', color: '#94a3b8', cursor: 'pointer', borderRadius: 8, fontSize: 14 };
const tabActive = { background: '#3b82f6', color: 'white' };

const twoColumns = { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24, marginBottom: 24 };
const card = { background: '#1e293b', borderRadius: 12, border: '1px solid #334155', overflow: 'hidden' };
const cardTitle = { padding: '16px 20px 8px 20px', fontSize: 12, fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase' };
const listContainer = { maxHeight: 300, overflowY: 'auto', padding: '0 12px 12px 12px' };
const listItem = { display: 'flex', alignItems: 'center', gap: 12, padding: 12, borderRadius: 8, cursor: 'pointer', marginBottom: 8, background: '#0f172a', border: '1px solid #334155' };
const listItemActive = { borderColor: '#3b82f6', background: '#1e3a5f' };
const emptyState = { textAlign: 'center', padding: 40, color: '#64748b', fontSize: 14 };

const controlsCard = { background: '#1e293b', borderRadius: 12, border: '1px solid #334155', padding: 20, marginBottom: 24 };
const controlsGrid = { display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 20, marginBottom: 20 };
const controlGroup = {};
const label = { display: 'block', fontSize: 12, fontWeight: 500, color: '#94a3b8', marginBottom: 8 };
const splitControl = { display: 'flex', alignItems: 'center', gap: 16 };
const splitValue = { fontFamily: 'monospace', fontSize: 13, color: '#3b82f6', minWidth: 140 };
const inputStyle = { width: '100%', padding: 10, background: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#e2e8f0', outline: 'none' };
const processBtn = { width: '100%', padding: 14, background: '#10b981', border: 'none', borderRadius: 8, fontSize: 14, fontWeight: 500, color: 'white', cursor: 'pointer' };
const targetButtons = { display: 'flex', gap: 10 };
const targetBtn = { padding: '8px 12px', fontSize: 13, background: '#0f172a', border: '1px solid #334155', borderRadius: 8, cursor: 'pointer', color: '#94a3b8', flex: 1 };
const targetBtnActive = { background: '#3b82f6', borderColor: '#3b82f6', color: 'white' };

const vizSection = { background: '#1e293b', borderRadius: 12, border: '1px solid #334155', padding: '0 0 20px 0', marginBottom: 24 };
const vizGrid = { display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12, padding: '8px 20px 0 20px' };
const vizBtn = { padding: 12, background: '#0f172a', border: '1px solid #334155', borderRadius: 8, color: '#e2e8f0', cursor: 'pointer', fontSize: 13, transition: 'all 0.15s' };

const summaryCard = { background: '#1e293b', borderRadius: 12, border: '1px solid #3b82f6', padding: '0 0 16px 0' };
const summaryGrid = { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 12, padding: '8px 20px' };
const summaryItem = { display: 'flex', flexDirection: 'column', gap: 4, padding: 10, background: '#0f172a', borderRadius: 8 };

// Modal styles
const modalOverlay = { position: 'fixed', top: 0, left: 0, right: 0, bottom: 0, background: 'rgba(0,0,0,0.85)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 1000 };
const modalStyle = { background: '#1e293b', borderRadius: 16, maxWidth: '90vw', maxHeight: '85vh', display: 'flex', flexDirection: 'column', border: '1px solid #334155' };
const modalHeader = { display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '16px 24px', borderBottom: '1px solid #334155' };
const closeBtn = { background: 'transparent', border: 'none', fontSize: 24, cursor: 'pointer', color: '#94a3b8' };
const modalBody = { padding: 24, overflow: 'auto', flex: 1 };

const statsGrid = { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 12, marginBottom: 20 };
const statCard = { padding: 12, background: '#0f172a', borderRadius: 8, fontSize: 13, color: '#e2e8f0' };

const tableWrapper = { overflowX: 'auto', marginTop: 16, maxHeight: 400, overflowY: 'auto' };
const table = { width: '100%', borderCollapse: 'collapse', fontSize: 13, minWidth: 500 };
const th = { padding: '10px 12px', textAlign: 'left', background: '#0f172a', borderBottom: '1px solid #334155', color: '#94a3b8', fontWeight: 600, position: 'sticky', top: 0, zIndex: 1 };
const td = { padding: '10px 12px', borderBottom: '1px solid #334155', color: '#e2e8f0' };

const section = { marginTop: 20 };
const sectionTitle = { fontSize: 14, fontWeight: 600, color: '#e2e8f0', marginBottom: 12 };
const infoBox = { marginTop: 20, padding: 16, background: '#0f172a', borderRadius: 8, fontSize: 13, color: '#94a3b8' };

const toastStyle = { position: 'fixed', bottom: 20, right: 20, background: '#1e293b', color: '#e2e8f0', padding: '12px 24px', borderRadius: 8, border: '1px solid #3b82f6', zIndex: 2000 };