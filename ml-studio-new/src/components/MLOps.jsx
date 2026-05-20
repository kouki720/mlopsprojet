// src/components/MLOps.jsx
import { useState, useEffect } from 'react';

export default function MLOps() {
  const [loading, setLoading] = useState(false);
  const [stagingModels, setStagingModels] = useState([]);
  const [productionModel, setProductionModel] = useState(null);
  const [registerResult, setRegisterResult] = useState(null);
  const [toastMessage, setToastMessage] = useState(null);
  const [activeTab, setActiveTab] = useState('register');
  
  const API_BASE = 'http://localhost:8000';

  useEffect(() => {
    fetchStagingModels();
    fetchProductionModel();
  }, []);

  const fetchStagingModels = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/mlflow_production/staging_models`);
      const data = await res.json();
      setStagingModels(data.models || []);
    } catch (error) {
      console.error("Erreur:", error);
    }
  };

  const fetchProductionModel = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/mlflow_production/production_model`);
      const data = await res.json();
      setProductionModel(data);
    } catch (error) {
      console.error("Erreur:", error);
    }
  };

  const registerBestModel = async () => {
    setLoading(true);
    setRegisterResult(null);
    
    try {
      const res = await fetch(`${API_BASE}/api/mlflow_production/register_best_model`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
      });
      const data = await res.json();
      
      if (data.error) {
        setToastMessage(`❌ Erreur: ${data.error}`);
      } else {
        setRegisterResult(data);
        setToastMessage(`✅ ${data.message}`);
        fetchStagingModels();
      }
    } catch (error) {
      setToastMessage(`❌ Erreur: ${error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const promoteToProduction = async (version) => {
    setLoading(true);
    
    try {
      const res = await fetch(`${API_BASE}/api/mlflow_production/promote_to_production`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ version: version })
      });
      const data = await res.json();
      
      if (data.error) {
        setToastMessage(`❌ ${data.error}`);
      } else {
        setToastMessage(`✅ ${data.message}`);
        fetchStagingModels();
        fetchProductionModel();
      }
    } catch (error) {
      setToastMessage(`❌ Erreur: ${error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const removeFromProduction = async () => {
    if (!productionModel || !productionModel.version) {
      setToastMessage("❌ Aucun modèle en Production");
      return;
    }
    
    if (!window.confirm(`⚠️ Êtes-vous sûr de vouloir retirer le modèle v${productionModel.version} de Production ?`)) {
      return;
    }
    
    setLoading(true);
    
    try {
      const res = await fetch(`${API_BASE}/api/mlflow_production/remove_from_production`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ version: productionModel.version })
      });
      const data = await res.json();
      
      if (data.error) {
        setToastMessage(`❌ ${data.error}`);
      } else {
        setToastMessage(`✅ ${data.message}`);
        fetchProductionModel();
      }
    } catch (error) {
      setToastMessage(`❌ Erreur: ${error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const removeFromStaging = async (version) => {
    if (!window.confirm(`⚠️ Êtes-vous sûr de vouloir retirer le modèle v${version} de Staging ?`)) {
      return;
    }
    
    setLoading(true);
    
    try {
      const res = await fetch(`${API_BASE}/api/mlflow_production/remove_from_staging`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ version: version })
      });
      const data = await res.json();
      
      if (data.error) {
        setToastMessage(`❌ ${data.error}`);
      } else {
        setToastMessage(`✅ ${data.message}`);
        fetchStagingModels();
      }
    } catch (error) {
      setToastMessage(`❌ Erreur: ${error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const Toast = () => {
    if (!toastMessage) return null;
    return <div style={toastStyle}>{toastMessage}</div>;
  };

  return (
    <div style={container}>
      <Toast />
      
      <h2 style={title}>📦 MLOps - Model Registry</h2>
      <p style={subtitle}>Gérez le cycle de vie de vos modèles</p>
      
      {/* Modèle actuel en Production */}
      {productionModel && productionModel.version && (
        <div style={productionCard}>
          <div style={productionIcon}>🚀</div>
          <div style={{ flex: 1 }}>
            <div style={productionTitle}>Modèle en Production</div>
            <div style={productionInfo}>
              Version v{productionModel.version} · R² = {(productionModel.r2 * 100).toFixed(2)}%
            </div>
            <div style={productionRun}>{productionModel.run_name}</div>
          </div>
          <button 
            onClick={removeFromProduction}
            disabled={loading}
            style={{ ...smallButton, background: '#ef4444' }}
          >
            🗑️ Retirer de Production
          </button>
        </div>
      )}
      
      {/* Tabs */}
      <div style={tabBar}>
        <button 
          onClick={() => setActiveTab('register')}
          style={{ ...tab, ...(activeTab === 'register' ? tabActive : {}) }}
        >
          📝 Enregistrer un modèle
        </button>
        <button 
          onClick={() => setActiveTab('promote')}
          style={{ ...tab, ...(activeTab === 'promote' ? tabActive : {}) }}
        >
          ⭐ Gérer les Staging
        </button>
      </div>
      
      {/* Tab 1: Enregistrer le meilleur modèle */}
      {activeTab === 'register' && (
        <div style={card}>
          <div style={cardTitle}>🎯 Enregistrer le meilleur modèle</div>
          <p style={description}>
            Parcourt tous vos entraînements, trouve celui avec le meilleur R²,
            et l'enregistre dans le Model Registry (en Staging).
          </p>
          
          <button 
            onClick={registerBestModel} 
            disabled={loading}
            style={{ ...button, ...primaryBtn, opacity: loading ? 0.6 : 1 }}
          >
            {loading ? '⏳ Recherche en cours...' : '🚀 Enregistrer le meilleur modèle'}
          </button>
          
          {registerResult && (
            <div style={resultCard}>
              <h4 style={resultTitle}>📊 Résultat</h4>
              {registerResult.success ? (
                <>
                  <div style={resultRow}>
                    <span>✅ Statut:</span>
                    <strong style={{ color: '#10b981' }}>Enregistré en Staging</strong>
                  </div>
                  <div style={resultRow}>
                    <span>🔖 Version:</span>
                    <strong>v{registerResult.version}</strong>
                  </div>
                  <div style={resultRow}>
                    <span>📈 R²:</span>
                    <strong>{(registerResult.r2 * 100).toFixed(2)}%</strong>
                  </div>
                  <div style={resultRow}>
                    <span>🤖 Modèle:</span>
                    <strong>{registerResult.model_id}</strong>
                  </div>
                </>
              ) : registerResult.already_registered ? (
                <div style={warningBox}>
                  ⚠️ {registerResult.message}
                </div>
              ) : (
                <div style={errorBox}>
                  ❌ {registerResult.message}
                </div>
              )}
            </div>
          )}
        </div>
      )}
      
      {/* Tab 2: Promouvoir et gérer les Staging */}
      {activeTab === 'promote' && (
        <div style={card}>
          <div style={cardTitle}>⭐ Modèles en Staging</div>
          <p style={description}>
            Gérez les modèles en Staging. Vous pouvez les promouvoir en Production ou les retirer.
            <br />
            <strong style={{ color: '#f59e0b' }}>Condition pour Production: R² ≥ 85%</strong>
          </p>
          
          {stagingModels.length === 0 ? (
            <div style={emptyBox}>
              📭 Aucun modèle en Staging. Utilisez l'onglet "Enregistrer" d'abord.
            </div>
          ) : (
            <div style={modelsList}>
              {stagingModels.map((model) => (
                <div key={model.version} style={modelCard}>
                  <div style={modelInfo}>
                    <div>
                      <span style={modelVersion}>v{model.version}</span>
                      <span style={modelR2}>R² = {(model.r2 * 100).toFixed(2)}%</span>
                    </div>
                    <div style={modelRun}>{model.run_name}</div>
                  </div>
                  <div style={modelButtons}>
                    <button 
                      onClick={() => promoteToProduction(model.version)}
                      disabled={loading || model.r2 < 0.85}
                      style={{ 
                        ...smallButton, 
                        background: model.r2 >= 0.85 ? '#10b981' : '#64748b',
                        cursor: model.r2 >= 0.85 ? 'pointer' : 'not-allowed'
                      }}
                    >
                      {model.r2 >= 0.85 ? '🚀 Promouvoir' : `⛔ R² < 85%`}
                    </button>
                    <button 
                      onClick={() => removeFromStaging(model.version)}
                      disabled={loading}
                      style={{ ...smallButton, background: '#ef4444' }}
                    >
                      🗑️ Retirer
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
      
      {/* Informations */}
      <div style={infoCard}>
        <h4 style={infoTitle}>💡 Comment ça fonctionne ?</h4>
        <ul style={infoList}>
          <li><strong>1. Entraînez</strong> plusieurs modèles dans l'onglet "Entraînement"</li>
          <li><strong>2. Enregistrez</strong> le meilleur modèle (automatiquement en Staging)</li>
          <li><strong>3. Promouvez</strong> le modèle en Production (seulement si R² ≥ 85%)</li>
          <li><strong>4. Retirez</strong> un modèle de Production ou Staging si nécessaire</li>
          <li><strong>5. Consultez</strong> les modèles dans MLflow UI → onglet "Models"</li>
        </ul>
      </div>
      
      <div style={infoCard}>
        <h4 style={infoTitle}>🔗 Liens utiles</h4>
        <ul style={infoList}>
          <li>📊 <a href="http://localhost:5000" target="_blank" style={link}>MLflow UI - Voir tous les runs</a></li>
          <li>📦 <a href="http://localhost:5000/#/models" target="_blank" style={link}>MLflow Models - Voir le Registry</a></li>
        </ul>
      </div>
    </div>
  );
}

// Styles
const container = { padding: 20, maxWidth: 1000, margin: '0 auto' };
const title = { fontSize: 24, fontWeight: 600, marginBottom: 8, color: '#e2e8f0' };
const subtitle = { fontSize: 14, color: '#94a3b8', marginBottom: 24 };

const tabBar = { display: 'flex', gap: 12, marginBottom: 20, borderBottom: '1px solid #334155', paddingBottom: 12 };
const tab = { padding: '8px 20px', background: 'transparent', border: 'none', color: '#94a3b8', cursor: 'pointer', borderRadius: 8, fontSize: 14 };
const tabActive = { background: '#3b82f6', color: 'white' };

const productionCard = { 
  background: 'linear-gradient(135deg, #1e293b 0%, #0f172a 100%)', 
  borderRadius: 12, 
  border: '1px solid #10b981', 
  padding: 20, 
  marginBottom: 24,
  display: 'flex',
  alignItems: 'center',
  gap: 16
};
const productionIcon = { fontSize: 40 };
const productionTitle = { fontSize: 12, color: '#94a3b8', marginBottom: 4 };
const productionInfo = { fontSize: 18, fontWeight: 600, color: '#10b981' };
const productionRun = { fontSize: 11, color: '#64748b', marginTop: 4 };

const card = { background: '#1e293b', borderRadius: 12, border: '1px solid #334155', padding: 24, marginBottom: 20 };
const cardTitle = { fontSize: 14, fontWeight: 600, color: '#e2e8f0', marginBottom: 16 };
const description = { fontSize: 13, color: '#94a3b8', marginBottom: 20, lineHeight: 1.5 };

const button = { border: 'none', borderRadius: 8, padding: '12px 24px', fontSize: 14, fontWeight: 500, color: 'white', cursor: 'pointer', width: '100%' };
const primaryBtn = { background: '#8b5cf6' };

const resultCard = { background: '#0f172a', borderRadius: 8, padding: 16, marginTop: 20 };
const resultTitle = { fontSize: 13, fontWeight: 600, color: '#e2e8f0', marginBottom: 12 };
const resultRow = { display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid #334155' };

const modelsList = { display: 'flex', flexDirection: 'column', gap: 12 };
const modelCard = { display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: 16, background: '#0f172a', borderRadius: 8, border: '1px solid #334155', flexWrap: 'wrap', gap: 10 };
const modelInfo = { flex: 1 };
const modelVersion = { fontSize: 14, fontWeight: 600, color: '#e2e8f0', marginRight: 12 };
const modelR2 = { fontSize: 12, color: '#10b981', fontFamily: 'monospace' };
const modelRun = { fontSize: 11, color: '#64748b', marginTop: 4 };
const modelButtons = { display: 'flex', gap: 8 };
const smallButton = { padding: '8px 16px', borderRadius: 6, fontSize: 12, fontWeight: 500, color: 'white', border: 'none', cursor: 'pointer' };

const warningBox = { padding: 12, background: '#f59e0b20', borderRadius: 8, color: '#f59e0b', fontSize: 13 };
const errorBox = { padding: 12, background: '#ef444420', borderRadius: 8, color: '#ef4444', fontSize: 13 };
const emptyBox = { padding: 40, textAlign: 'center', color: '#64748b', fontSize: 13 };

const infoCard = { background: '#1e293b', borderRadius: 12, border: '1px solid #334155', padding: 20, marginTop: 20 };
const infoTitle = { fontSize: 14, fontWeight: 600, color: '#e2e8f0', marginBottom: 12 };
const infoList = { margin: 0, paddingLeft: 20, color: '#94a3b8', fontSize: 13, lineHeight: 1.8 };
const link = { color: '#3b82f6', textDecoration: 'none' };

const toastStyle = { position: 'fixed', bottom: 20, right: 20, background: '#1e293b', color: '#e2e8f0', padding: '12px 24px', borderRadius: 8, border: '1px solid #3b82f6', zIndex: 2000 };