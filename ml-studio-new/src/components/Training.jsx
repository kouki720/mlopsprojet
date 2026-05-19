// src/components/Training.jsx
import { useState, useEffect } from 'react';

export default function Training({ selectedModels }) {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState(null);
  const [selectedDatasetType, setSelectedDatasetType] = useState(null);
  const [activeModel, setActiveModel] = useState('random_forest');
  const [params, setParams] = useState({});
  const [tuning, setTuning] = useState(false);
  const [tuneMethod, setTuneMethod] = useState('optuna');
  const [trainMode, setTrainMode] = useState('scratch');
  const [training, setTraining] = useState(false);
  const [trainingResult, setTrainingResult] = useState(null);
  const [useTopFeatures, setUseTopFeatures] = useState(false);
  const [nTopFeatures, setNTopFeatures] = useState(15);
  const [targetColumn, setTargetColumn] = useState('price_usd');
  const [runName, setRunName] = useState('');
  const [loading, setLoading] = useState(false);
  const [toastMessage, setToastMessage] = useState(null);

  const API_BASE = 'http://localhost:8000';

  const models = [
    { id: 'random_forest', name: 'Random Forest', type: 'Ensemble', color: '#10b981' },
    { id: 'xgboost', name: 'XGBoost', type: 'Gradient Boosting', color: '#3b82f6' },
    { id: 'gradient_boosting', name: 'Gradient Boosting', type: 'Ensemble', color: '#8b5cf6' },
    { id: 'adaboost', name: 'AdaBoost', type: 'Ensemble', color: '#f59e0b' },
    { id: 'decision_tree', name: 'Decision Tree', type: 'Tree', color: '#ef4444' },
    { id: 'linear_regression', name: 'Linear Regression', type: 'Linear', color: '#ec4899' },
    { id: 'svr', name: 'SVR', type: 'Kernel', color: '#06b6d4' }
  ];

  const modelParams = {
    random_forest: [
      { key: 'n_estimators', label: '🌲 N_estimators', min: 50, max: 300, default: 100, step: 10, type: 'int' },
      { key: 'max_depth', label: '📏 Max_depth', min: 5, max: 30, default: 15, step: 1, type: 'int' },
      { key: 'min_samples_split', label: '✂️ Min_samples_split', min: 2, max: 20, default: 2, step: 1, type: 'int' },
      { key: 'min_samples_leaf', label: '🍃 Min_samples_leaf', min: 1, max: 10, default: 1, step: 1, type: 'int' }
    ],
    xgboost: [
      { key: 'n_estimators', label: '🌲 N_estimators', min: 50, max: 300, default: 100, step: 10, type: 'int' },
      { key: 'max_depth', label: '📏 Max_depth', min: 3, max: 15, default: 6, step: 1, type: 'int' },
      { key: 'learning_rate', label: '📚 Learning_rate', min: 0.01, max: 0.3, default: 0.1, step: 0.01, type: 'float' },
      { key: 'subsample', label: '🎲 Subsample', min: 0.5, max: 1.0, default: 0.8, step: 0.05, type: 'float' }
    ],
    gradient_boosting: [
      { key: 'n_estimators', label: '🌲 N_estimators', min: 50, max: 300, default: 100, step: 10, type: 'int' },
      { key: 'max_depth', label: '📏 Max_depth', min: 3, max: 10, default: 5, step: 1, type: 'int' },
      { key: 'learning_rate', label: '📚 Learning_rate', min: 0.01, max: 0.3, default: 0.1, step: 0.01, type: 'float' }
    ],
    adaboost: [
      { key: 'n_estimators', label: '🌲 N_estimators', min: 50, max: 300, default: 100, step: 10, type: 'int' },
      { key: 'learning_rate', label: '📚 Learning_rate', min: 0.01, max: 2.0, default: 1.0, step: 0.1, type: 'float' }
    ],
    decision_tree: [
      { key: 'max_depth', label: '📏 Max_depth', min: 3, max: 20, default: 10, step: 1, type: 'int' },
      { key: 'min_samples_split', label: '✂️ Min_samples_split', min: 2, max: 20, default: 2, step: 1, type: 'int' },
      { key: 'min_samples_leaf', label: '🍃 Min_samples_leaf', min: 1, max: 10, default: 1, step: 1, type: 'int' }
    ],
    linear_regression: [
      { key: 'fit_intercept', label: '📐 Fit_intercept', type: 'bool', default: true }
    ],
    svr: [
      { key: 'C', label: 'C Régularisation', min: 0.1, max: 10, default: 1.0, step: 0.5, type: 'float' },
      { key: 'epsilon', label: 'ε Epsilon', min: 0.01, max: 0.5, default: 0.1, step: 0.01, type: 'float' }
    ]
  };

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
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/training/datasets`);
      const data = await res.json();
      setDatasets(data);
    } catch (error) {
      setToastMessage("Erreur chargement datasets: " + error.message);
    }
    setLoading(false);
  };

  const currentModel = models.find(m => m.id === activeModel);
  const currentParams = modelParams[activeModel] || [];

  const getParam = (key, def) => params[activeModel]?.[key] ?? def;
  const setParam = (key, val) => {
    setParams(p => ({
      ...p,
      [activeModel]: { ...p[activeModel], [key]: val }
    }));
  };

  const handleAutoTune = async () => {
    if (!selectedDataset) {
      setToastMessage("Sélectionnez un dataset d'abord");
      return;
    }

    setTuning(true);
    try {
      const res = await fetch(`${API_BASE}/api/training/tune`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: selectedDataset.id,
          dataset_type: selectedDatasetType,
          model_id: activeModel,
          method: tuneMethod,
          n_trials: 50,
          use_top_features: useTopFeatures,
          n_top_features: nTopFeatures,
          target_column: targetColumn
        })
      });
      const data = await res.json();
      
      if (res.ok) {
        setToastMessage(`✅ Auto-tune terminé! Meilleur score: ${data.best_score.toFixed(4)}`);
        Object.entries(data.best_params).forEach(([key, value]) => {
          setParam(key, value);
        });
      } else {
        setToastMessage("Erreur auto-tune");
      }
    } catch (error) {
      setToastMessage("Erreur: " + error.message);
    }
    setTuning(false);
  };

  const handleTrain = async () => {
    if (!selectedDataset) {
      setToastMessage("Sélectionnez un dataset d'abord");
      return;
    }

    setTraining(true);
    const currentParamsObj = {};
    currentParams.forEach(p => {
      currentParamsObj[p.key] = getParam(p.key, p.default);
    });

    try {
      const res = await fetch(`${API_BASE}/api/training/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: selectedDataset.id,
          dataset_type: selectedDatasetType,
          model_id: activeModel,
          params: currentParamsObj,
          use_top_features: useTopFeatures,
          n_top_features: nTopFeatures,
          target_column: targetColumn,
          run_name: runName || `${activeModel}_${selectedDataset.name}_${targetColumn}`
        })
      });
      const data = await res.json();
      
      if (res.ok) {
        setTrainingResult(data);
        setToastMessage(`✅ Entraînement terminé! R²: ${data.train_metrics.r2.toFixed(4)}`);
      } else {
        setToastMessage("Erreur entraînement");
      }
    } catch (error) {
      setToastMessage("Erreur: " + error.message);
    }
    setTraining(false);
  };

  const handleSaveConfig = async () => {
    const currentParamsObj = {};
    currentParams.forEach(p => {
      currentParamsObj[p.key] = getParam(p.key, p.default);
    });

    try {
      const res = await fetch(`${API_BASE}/api/training/save_params`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: activeModel,
          params: currentParamsObj,
          name: `${activeModel}_config`
        })
      });
      if (res.ok) {
        setToastMessage("✅ Configuration sauvegardée!");
      }
    } catch (error) {
      setToastMessage("Erreur sauvegarde");
    }
  };

  const handleResetParams = () => {
    currentParams.forEach(p => {
      setParam(p.key, p.default);
    });
    setToastMessage("Paramètres réinitialisés");
  };

  const Toast = () => {
    if (!toastMessage) return null;
    return <div style={toastStyle}>{toastMessage}</div>;
  };

  const ResultModal = () => {
    if (!trainingResult) return null;
    
    return (
      <div style={modalOverlay} onClick={() => setTrainingResult(null)}>
        <div style={modalStyle} onClick={e => e.stopPropagation()}>
          <div style={modalHeader}>
            <h3>📊 Résultats de l'entraînement</h3>
            <button onClick={() => setTrainingResult(null)} style={closeBtn}>✕</button>
          </div>
          <div style={modalBody}>
            <div style={statsGrid}>
              <div style={statCard}>🎯 Modèle: {currentModel?.name}</div>
              <div style={statCard}>📊 Dataset: {selectedDataset?.name}</div>
              <div style={statCard}>🎯 Target: {trainingResult.target_column}</div>
              <div style={statCard}>⏱️ Temps: {trainingResult.training_time.toFixed(2)}s</div>
            </div>
            
            <div style={section}>
              <h4 style={sectionTitle}>📈 Métriques d'entraînement</h4>
              <div style={statsGrid}>
                <div style={statCard}>R²: {trainingResult.train_metrics?.r2?.toFixed(4)}</div>
                <div style={statCard}>MSE: {trainingResult.train_metrics?.mse?.toFixed(4)}</div>
                <div style={statCard}>RMSE: {trainingResult.train_metrics?.rmse?.toFixed(4)}</div>
                <div style={statCard}>MAE: {trainingResult.train_metrics?.mae?.toFixed(4)}</div>
                <div style={statCard}>Bias: {trainingResult.train_metrics?.bias?.toFixed(4)}</div>
              </div>
            </div>
            
            {trainingResult.test_metrics && (
              <div style={section}>
                <h4 style={sectionTitle}>🧪 Métriques de test</h4>
                <div style={statsGrid}>
                  <div style={statCard}>R²: {trainingResult.test_metrics?.r2?.toFixed(4)}</div>
                  <div style={statCard}>MSE: {trainingResult.test_metrics?.mse?.toFixed(4)}</div>
                  <div style={statCard}>RMSE: {trainingResult.test_metrics?.rmse?.toFixed(4)}</div>
                  <div style={statCard}>MAE: {trainingResult.test_metrics?.mae?.toFixed(4)}</div>
                  <div style={statCard}>Bias: {trainingResult.test_metrics?.bias?.toFixed(4)}</div>
                </div>
              </div>
            )}
            
            <div style={section}>
              <h4 style={sectionTitle}>📐 Shapes</h4>
              <div style={statsGrid}>
                <div style={statCard}>X_train: {trainingResult.X_train_shape?.[0]} × {trainingResult.X_train_shape?.[1]}</div>
                {trainingResult.X_test_shape && (
                  <div style={statCard}>X_test: {trainingResult.X_test_shape?.[0]} × {trainingResult.X_test_shape?.[1]}</div>
                )}
              </div>
            </div>
            
            <div style={infoBox}>
              <strong>💡 MLflow:</strong> Les métriques et le modèle ont été sauvegardés dans MLflow
            </div>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div style={container}>
      <Toast />
      <ResultModal />
      
      <h2 style={title}>🎯 Entraînement des Modèles</h2>
      <p style={subtitle}>Sélectionnez un dataset prétraité, configurez votre modèle et lancez l'entraînement</p>
      
      <div style={twoColumns}>
        {/* Dataset selector */}
        <div style={card}>
          <div style={cardTitle}>📁 Dataset prétraité</div>
          <div style={listContainer}>
            {datasets.map(ds => (
              <div 
                key={ds.id} 
                onClick={() => { setSelectedDataset(ds); setSelectedDatasetType(ds.type); setRunName(ds.name); }}
                style={{ ...listItem, ...(selectedDataset?.id === ds.id ? listItemActive : {}) }}
              >
                <span>{ds.type === 'with_outliers' ? '⚠️' : '✅'}</span>
                <div style={{ flex: 1 }}>
                  <div style={{ fontWeight: 500 }}>{ds.name}</div>
                  <div style={{ fontSize: 11, color: '#64748b' }}>{ds.rows} lignes · {ds.columns} colonnes</div>
                </div>
                {selectedDataset?.id === ds.id && <span>✓</span>}
              </div>
            ))}
            {datasets.length === 0 && (
              <div style={emptyState}>
                Aucun dataset prétraité. Allez dans l'onglet "Visualisation" pour en créer.
              </div>
            )}
          </div>
          
          <div style={divider} />
          
          <div style={cardTitle}>⚙️ Options</div>
          
          {/* Choix de la target */}
          <div style={formGroup}>
            <label style={label}>🎯 Variable cible</label>
            <div style={targetButtons}>
              <button 
                onClick={() => setTargetColumn('price_usd')}
                style={{ ...targetBtn, ...(targetColumn === 'price_usd' ? targetBtnActive : {}) }}
              >
                price_usd (prix réel)
              </button>
              <button 
                onClick={() => setTargetColumn('log_price')}
                style={{ ...targetBtn, ...(targetColumn === 'log_price' ? targetBtnActive : {}) }}
              >
                log_price (logarithme)
              </button>
            </div>
          </div>
          
          <div style={checkboxRow}>
            <input 
              type="checkbox" 
              checked={useTopFeatures} 
              onChange={e => setUseTopFeatures(e.target.checked)}
              style={{ width: 18, height: 18, cursor: 'pointer' }}
            />
            <span style={{ fontSize: 13, color: '#e2e8f0' }}>⭐ Utiliser uniquement les top features corrélées</span>
          </div>
          
          {useTopFeatures && (
            <div style={formGroup}>
              <label style={label}>Nombre de top features</label>
              <input 
                type="range" 
                min={5} 
                max={30} 
                step={5} 
                value={nTopFeatures} 
                onChange={e => setNTopFeatures(Number(e.target.value))}
                style={{ width: '100%' }}
              />
              <div style={{ textAlign: 'center', fontSize: 12, color: '#3b82f6', marginTop: 4 }}>
                {nTopFeatures} meilleures features
              </div>
            </div>
          )}
        </div>
        
        {/* Model config */}
        <div style={card}>
          <div style={flexBetween}>
            <div>
              <div style={cardTitle}>🤖 Modèle à configurer</div>
            </div>
            <select value={trainMode} onChange={e => setTrainMode(e.target.value)} style={selectStyle}>
              <option value="scratch">Entraîner from scratch</option>
              <option value="pretrained">Charger pré-entraîné</option>
            </select>
          </div>
          
          <div style={modelGrid}>
            {models.map(m => (
              <div 
                key={m.id} 
                onClick={() => setActiveModel(m.id)}
                style={{ ...modelCard, ...(activeModel === m.id ? { ...modelCardActive, borderColor: m.color } : {}) }}
              >
                <div style={{ ...modelDot, background: m.color }} />
                <div>
                  <div style={{ fontSize: 13, fontWeight: 500, color: '#e2e8f0' }}>{m.name}</div>
                  <div style={{ fontSize: 10, color: '#64748b' }}>{m.type}</div>
                </div>
                {!selectedModels?.includes(m.id) && activeModel !== m.id && (
                  <span style={offBadge}>off</span>
                )}
              </div>
            ))}
          </div>
          
          <div style={divider} />
          
          <div style={cardTitle}>⚙️ Hyperparamètres</div>
          <div style={paramsContainer}>
            {currentParams.map(p => (
              <div key={p.key} style={paramGroup}>
                <div style={flexBetween}>
                  <span style={paramLabel}>{p.label}</span>
                  <span style={{ ...paramValue, color: currentModel?.color }}>
                    {p.type === 'bool' 
                      ? (getParam(p.key, p.default) ? '✓ True' : '✗ False')
                      : Number(getParam(p.key, p.default)).toFixed(p.step < 0.1 ? 3 : 0)
                    }
                  </span>
                </div>
                {p.type === 'bool' ? (
                  <div style={boolSwitch}>
                    <button 
                      onClick={() => setParam(p.key, true)}
                      style={{ ...boolBtn, ...(getParam(p.key, p.default) === true ? boolBtnActive : {}) }}
                    >True</button>
                    <button 
                      onClick={() => setParam(p.key, false)}
                      style={{ ...boolBtn, ...(getParam(p.key, p.default) === false ? boolBtnActive : {}) }}
                    >False</button>
                  </div>
                ) : (
                  <>
                    <input 
                      type="range" 
                      min={p.min} 
                      max={p.max} 
                      step={p.step} 
                      value={getParam(p.key, p.default)}
                      onChange={e => setParam(p.key, parseFloat(e.target.value))}
                      style={rangeInput}
                    />
                    <div style={rangeHints}>
                      <span>{p.min}</span>
                      <span>{p.max}</span>
                    </div>
                  </>
                )}
              </div>
            ))}
          </div>
          
          <div style={divider} />
          
          <div style={cardTitle}>⚡ Auto-tuning</div>
          <div style={tuneButtons}>
            <button onClick={() => setTuneMethod('optuna')} style={{ ...methodBtn, ...(tuneMethod === 'optuna' ? methodBtnActive : {}) }}>
              Optuna
            </button>
            <button onClick={() => setTuneMethod('gridsearch')} style={{ ...methodBtn, ...(tuneMethod === 'gridsearch' ? methodBtnActive : {}) }}>
              GridSearch
            </button>
            <button onClick={() => setTuneMethod('randomsearch')} style={{ ...methodBtn, ...(tuneMethod === 'randomsearch' ? methodBtnActive : {}) }}>
              RandomSearch
            </button>
            <button onClick={handleAutoTune} style={tuneBtn} disabled={tuning || !selectedDataset}>
              {tuning ? '⏳ Tuning...' : '⚡ Lancer auto-tune'}
            </button>
          </div>
          
          {tuning && (
            <div style={tuneProgress}>
              <div style={{ fontSize: 12, color: '#94a3b8' }}>
                {tuneMethod === 'optuna' ? 'Optuna — Optimisation bayésienne' : 
                 tuneMethod === 'gridsearch' ? 'GridSearchCV — Recherche exhaustive' : 
                 'RandomSearchCV — Recherche aléatoire'}
              </div>
              <div style={progressBar}>
                <div style={{ ...progressFill, animation: 'progress 2s ease-in-out infinite' }} />
              </div>
            </div>
          )}
          
          <div style={actionButtons}>
            <button onClick={handleSaveConfig} style={secondaryBtn}>💾 Sauvegarder config</button>
            <button onClick={handleResetParams} style={secondaryBtn}>🔄 Réinitialiser</button>
            <button onClick={handleTrain} style={primaryBtn} disabled={!selectedDataset || training}>
              {training ? '⏳ Entraînement...' : '🚀 Lancer l\'entraînement'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

// Styles
const container = { padding: 20, maxWidth: 1400, margin: '0 auto' };
const title = { fontSize: 24, fontWeight: 600, marginBottom: 8, color: '#e2e8f0' };
const subtitle = { fontSize: 14, color: '#94a3b8', marginBottom: 24 };
const twoColumns = { display: 'grid', gridTemplateColumns: '360px 1fr', gap: 24 };
const card = { background: '#1e293b', borderRadius: 12, border: '1px solid #334155', overflow: 'hidden', padding: 20 };
const cardTitle = { fontSize: 11, fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 12 };
const listContainer = { maxHeight: 250, overflowY: 'auto', marginBottom: 16 };
const listItem = { display: 'flex', alignItems: 'center', gap: 12, padding: 10, borderRadius: 8, cursor: 'pointer', marginBottom: 6, background: '#0f172a', border: '1px solid #334155' };
const listItemActive = { borderColor: '#3b82f6', background: '#1e3a5f' };
const emptyState = { textAlign: 'center', padding: 30, color: '#64748b', fontSize: 13 };
const divider = { height: 1, background: '#334155', margin: '16px 0' };
const formGroup = { marginTop: 12 };
const label = { display: 'block', fontSize: 12, color: '#94a3b8', marginBottom: 6 };
const checkboxRow = { display: 'flex', alignItems: 'center', gap: 10, marginTop: 10 };
const selectStyle = { padding: '6px 12px', background: '#0f172a', border: '1px solid #334155', borderRadius: 6, color: '#e2e8f0', fontSize: 12 };
const flexBetween = { display: 'flex', justifyContent: 'space-between', alignItems: 'center' };
const modelGrid = { display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 8, marginBottom: 16 };
const modelCard = { display: 'flex', alignItems: 'center', gap: 10, padding: '8px 12px', borderRadius: 8, border: '1px solid #334155', cursor: 'pointer', transition: 'all 0.15s' };
const modelCardActive = { background: '#0f172a' };
const modelDot = { width: 8, height: 8, borderRadius: '50%', flexShrink: 0 };
const offBadge = { marginLeft: 'auto', fontSize: 10, color: '#64748b' };
const paramsContainer = { display: 'flex', flexDirection: 'column', gap: 14, marginBottom: 16 };
const paramGroup = {};
const paramLabel = { fontSize: 12, color: '#94a3b8' };
const paramValue = { fontSize: 13, fontFamily: 'monospace', fontWeight: 500 };
const rangeInput = { width: '100%', margin: '8px 0' };
const rangeHints = { display: 'flex', justifyContent: 'space-between', fontSize: 10, color: '#64748b' };
const boolSwitch = { display: 'flex', gap: 8, marginTop: 8 };
const boolBtn = { padding: '4px 12px', fontSize: 12, background: '#0f172a', border: '1px solid #334155', borderRadius: 6, cursor: 'pointer', color: '#94a3b8' };
const boolBtnActive = { background: '#3b82f6', borderColor: '#3b82f6', color: 'white' };
const tuneButtons = { display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 12 };
const methodBtn = { padding: '6px 12px', fontSize: 12, background: '#0f172a', border: '1px solid #334155', borderRadius: 6, cursor: 'pointer', color: '#94a3b8' };
const methodBtnActive = { borderColor: '#3b82f6', color: '#3b82f6', background: '#1e3a5f' };
const tuneBtn = { padding: '6px 16px', fontSize: 12, background: '#8b5cf6', border: 'none', borderRadius: 6, cursor: 'pointer', color: 'white', marginLeft: 'auto' };
const tuneProgress = { marginTop: 12, padding: 12, background: '#0f172a', borderRadius: 8 };
const progressBar = { height: 4, background: '#334155', borderRadius: 2, overflow: 'hidden', marginTop: 8 };
const progressFill = { height: '100%', width: '30%', background: '#8b5cf6', borderRadius: 2 };
const actionButtons = { display: 'flex', gap: 10, marginTop: 16 };
const secondaryBtn = { padding: '8px 16px', fontSize: 12, background: '#0f172a', border: '1px solid #334155', borderRadius: 6, cursor: 'pointer', color: '#94a3b8' };
const primaryBtn = { padding: '8px 20px', fontSize: 13, background: '#10b981', border: 'none', borderRadius: 6, cursor: 'pointer', color: 'white', fontWeight: 500 };
const toastStyle = { position: 'fixed', bottom: 20, right: 20, background: '#1e293b', color: '#e2e8f0', padding: '12px 24px', borderRadius: 8, border: '1px solid #3b82f6', zIndex: 2000 };
const modalOverlay = { position: 'fixed', top: 0, left: 0, right: 0, bottom: 0, background: 'rgba(0,0,0,0.85)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 1000 };
const modalStyle = { background: '#1e293b', borderRadius: 16, maxWidth: '90vw', width: 700, maxHeight: '85vh', display: 'flex', flexDirection: 'column', border: '1px solid #334155' };
const modalHeader = { display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '16px 24px', borderBottom: '1px solid #334155' };
const closeBtn = { background: 'transparent', border: 'none', fontSize: 24, cursor: 'pointer', color: '#94a3b8' };
const modalBody = { padding: 24, overflow: 'auto', flex: 1 };
const statsGrid = { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 12, marginBottom: 20 };
const statCard = { padding: 12, background: '#0f172a', borderRadius: 8, fontSize: 13, color: '#e2e8f0' };
const section = { marginTop: 20 };
const sectionTitle = { fontSize: 14, fontWeight: 600, color: '#e2e8f0', marginBottom: 12 };
const infoBox = { marginTop: 20, padding: 12, background: '#0f172a', borderRadius: 8, fontSize: 12, color: '#94a3b8', borderLeft: '3px solid #3b82f6' };
const targetButtons = { display: 'flex', gap: 10, marginTop: 6 };
const targetBtn = { padding: '8px 16px', fontSize: 13, background: '#0f172a', border: '1px solid #334155', borderRadius: 8, cursor: 'pointer', color: '#94a3b8', flex: 1 };
const targetBtnActive = { background: '#3b82f6', borderColor: '#3b82f6', color: 'white' };