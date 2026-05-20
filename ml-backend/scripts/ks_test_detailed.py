# ml-backend/scripts/ks_test_detailed.py
"""
Test KS (Kolmogorov-Smirnov) par feature pour la détection de drift
"""

import pandas as pd
import numpy as np
import os
from scipy import stats
import matplotlib.pyplot as plt
from datetime import datetime

# Configuration
DATASETS_PRETRAITES_DIR = "datasets_pretraites"
SEUIL_ALPHA = 0.05  # Seuil de signification (5%)

def load_data():
    """Charge les données de référence et simule un drift"""
    # Trouver un fichier train
    with_dir = os.path.join(DATASETS_PRETRAITES_DIR, "with_outliers")
    train_file = None
    
    for f in os.listdir(with_dir):
        if 'train' in f and f.endswith('.csv'):
            train_file = f
            break
    
    if not train_file:
        raise FileNotFoundError("Aucun fichier train trouvé")
    
    train_path = os.path.join(with_dir, train_file)
    df = pd.read_csv(train_path)
    
    # Séparer X et y
    if 'price_usd' in df.columns:
        target = 'price_usd'
    elif 'log_price' in df.columns:
        target = 'log_price'
    else:
        target = df.columns[-1]
    
    X_ref = df.drop(columns=[target])
    print(f"📊 Données de référence: {X_ref.shape}")
    
    # Simuler un drift
    X_prod = X_ref.copy()
    numeric_cols = X_prod.select_dtypes(include=[np.number]).columns.tolist()
    
    for i, col in enumerate(numeric_cols[:3]):
        X_prod[col] = X_prod[col] * (1.2 + i * 0.1) + np.random.normal(0, 0.3, len(X_prod))
        print(f"   Drift appliqué sur: {col}")
    
    return X_ref, X_prod

def ks_test_feature(ref_data, prod_data, feature_name):
    """Test KS pour une feature spécifique"""
    # Nettoyer les NaN
    ref_clean = ref_data.dropna()
    prod_clean = prod_data.dropna()
    
    if len(ref_clean) == 0 or len(prod_clean) == 0:
        return None
    
    # Test KS
    statistic, p_value = stats.ks_2samp(ref_clean, prod_clean)
    has_drift = p_value < SEUIL_ALPHA
    
    return {
        'feature': feature_name,
        'ks_statistic': statistic,
        'p_value': p_value,
        'has_drift': has_drift,
        'n_ref': len(ref_clean),
        'n_prod': len(prod_clean),
        'mean_ref': ref_clean.mean(),
        'mean_prod': prod_clean.mean(),
        'std_ref': ref_clean.std(),
        'std_prod': prod_clean.std()
    }

def plot_distribution_comparison(ref_data, prod_data, feature_name, output_dir="images"):
    """Génère un graphique comparant les deux distributions"""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Histogramme
    axes[0].hist(ref_data, bins=50, alpha=0.5, label='Référence', color='#3b82f6')
    axes[0].hist(prod_data, bins=50, alpha=0.5, label='Production', color='#ef4444')
    axes[0].set_xlabel(feature_name)
    axes[0].set_ylabel('Fréquence')
    axes[0].set_title(f'Distribution de {feature_name}')
    axes[0].legend()
    axes[0].set_facecolor('#1e293b')
    
    # Box plot (version corrigée pour matplotlib 3.9+)
    box_data = [ref_data, prod_data]
    bp = axes[1].boxplot(box_data, tick_labels=['Référence', 'Production'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#3b82f6')
    bp['boxes'][1].set_facecolor('#ef4444')
    axes[1].set_ylabel(feature_name)
    axes[1].set_title(f'Box plot de {feature_name}')
    axes[1].set_facecolor('#1e293b')
    
    fig.patch.set_facecolor('#0f172a')
    plt.tight_layout()
    
    filename = f"{output_dir}/ks_test_{feature_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(filename, facecolor='#0f172a')
    plt.close()
    
    return filename

def generate_table(results):
    """Génère le tableau HTML"""
    if not results:
        return "<p>Aucune donnée</p>"
    
    rows = ""
    for r in results:
        drift_class = "drift-true" if r['has_drift'] else "drift-false"
        drift_text = "⚠️ DRIFT" if r['has_drift'] else "✅ OK"
        
        rows += f"""
        <tr>
            <td><code>{r['feature']}</code></td>
            <td>{r['ks_statistic']:.4f}</td>
            <td>{r['p_value']:.6f}</td>
            <td class="{drift_class}">{drift_text}</td>
            <td>{r['mean_ref']:.4f} → {r['mean_prod']:.4f}</td>
            <td>{r['std_ref']:.4f} → {r['std_prod']:.4f}</td>
        </tr>
        """
    
    return f"""
    <div style="overflow-x: auto;">
        <table style="width: 100%; border-collapse: collapse;">
            <thead>
                <tr style="background-color: #0f172a;">
                    <th style="padding: 12px; text-align: left;">Feature</th>
                    <th style="padding: 12px; text-align: left;">KS Statistic</th>
                    <th style="padding: 12px; text-align: left;">P-value</th>
                    <th style="padding: 12px; text-align: left;">Drift</th>
                    <th style="padding: 12px; text-align: left;">Moyenne (Ref → Prod)</th>
                    <th style="padding: 12px; text-align: left;">Écart-type (Ref → Prod)</th>
                </tr>
            </thead>
            <tbody>
                {rows}
            </tbody>
        </table>
    </div>
    """

def generate_ks_report(results, output_file="ks_test_report.html"):
    """Génère un rapport HTML des résultats KS-test"""
    
    drifted_features = [r for r in results if r['has_drift']]
    stable_features = [r for r in results if not r['has_drift']]
    
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Rapport KS-test - Détection de Data Drift</title>
    <meta charset="UTF-8">
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #1e293b; color: #e2e8f0; }}
        h1, h2 {{ color: #3b82f6; }}
        .summary {{ background-color: #0f172a; padding: 20px; border-radius: 10px; margin-bottom: 20px; }}
        .metric {{ display: inline-block; margin-right: 40px; }}
        .metric-value {{ font-size: 28px; font-weight: bold; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #334155; }}
        th {{ background-color: #0f172a; }}
        .drift-true {{ color: #ef4444; font-weight: bold; }}
        .drift-false {{ color: #10b981; }}
        .info {{ background-color: #3b82f620; padding: 15px; border-radius: 8px; margin: 20px 0; }}
    </style>
</head>
<body>
    <h1>📊 Rapport KS-test - Détection de Data Drift</h1>
    <p>Généré le: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <p>Seuil de signification: α = {SEUIL_ALPHA} (p-value < {SEUIL_ALPHA} = drift détecté)</p>
    
    <div class="summary">
        <h2>📊 Résumé</h2>
        <div class="metric">
            <div>🔬 Features analysées</div>
            <div class="metric-value">{len(results)}</div>
        </div>
        <div class="metric">
            <div>⚠️ Features driftées</div>
            <div class="metric-value">{len(drifted_features)}</div>
        </div>
        <div class="metric">
            <div>✅ Features stables</div>
            <div class="metric-value">{len(stable_features)}</div>
        </div>
        <div class="metric">
            <div>📈 Taux de drift</div>
            <div class="metric-value">{len(drifted_features)/len(results)*100:.1f}%</div>
        </div>
    </div>
    
    <h2>⚠️ Features avec drift détecté (p-value < {SEUIL_ALPHA})</h2>
    {generate_table(drifted_features) if drifted_features else '<p>Aucune feature driftée détectée ✅</p>'}
    
    <h2>✅ Features stables (p-value ≥ {SEUIL_ALPHA})</h2>
    {generate_table(stable_features) if stable_features else '<p>Aucune feature stable</p>'}
    
    <div class="info">
        <strong>💡 Interprétation du test KS:</strong><br>
        - <strong>p-value &lt; {SEUIL_ALPHA}</strong> : Les distributions sont significativement différentes → DRIFT<br>
        - <strong>p-value ≥ {SEUIL_ALPHA}</strong> : Les distributions sont similaires → PAS DE DRIFT<br>
        - <strong>KS statistic</strong> : Mesure la distance maximale entre les deux distributions (0 = identiques, 1 = très différentes)
    </div>
    
    <div class="info">
        <strong>🔧 Recommandations:</strong><br>
        - Si &gt; 30% des features driftées → Ré-entraînement recommandé<br>
        - Si &gt; 15% des features driftées → Surveillance renforcée<br>
        - Analyser les features driftées pour comprendre la cause du changement
    </div>
</body>
</html>
    """
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return output_file

def main():
    print("=" * 70)
    print("🔬 TEST KS (Kolmogorov-Smirnov) PAR FEATURE")
    print("=" * 70)
    print("\nLe test KS compare la distribution de chaque feature")
    print("entre les données de référence et de production.")
    print(f"Seuil de signification: α = {SEUIL_ALPHA}\n")
    
    # Charger les données
    print("📂 Chargement des données...")
    X_ref, X_prod = load_data()
    
    # Analyser chaque feature
    print("\n🔬 Analyse des features numériques...")
    print("-" * 70)
    results = []
    
    numeric_cols = X_ref.select_dtypes(include=[np.number]).columns
    
    for i, col in enumerate(numeric_cols):
        print(f"   Analyse de {col}... ({i+1}/{len(numeric_cols)})")
        result = ks_test_feature(X_ref[col], X_prod[col], col)
        if result:
            results.append(result)
            # Générer un graphique pour les features driftées
            if result['has_drift']:
                plot_distribution_comparison(
                    X_ref[col].dropna(), 
                    X_prod[col].dropna(), 
                    col
                )
    
    # Afficher les résultats
    print("\n" + "=" * 70)
    print("📊 RÉSULTATS DU TEST KS")
    print("=" * 70)
    
    drifted = [r for r in results if r['has_drift']]
    stable = [r for r in results if not r['has_drift']]
    
    print(f"\n⚠️ Features avec drift ({len(drifted)}):")
    for r in drifted:
        print(f"   - {r['feature']}: KS={r['ks_statistic']:.4f}, p-value={r['p_value']:.6f}")
    
    print(f"\n✅ Features stables ({len(stable)}):")
    for r in stable[:10]:
        print(f"   - {r['feature']}: KS={r['ks_statistic']:.4f}, p-value={r['p_value']:.6f}")
    if len(stable) > 10:
        print(f"   ... et {len(stable)-10} autres")
    
    # Générer le rapport HTML
    print("\n📄 Génération du rapport HTML...")
    report_file = generate_ks_report(results)
    print(f"   Rapport généré: {report_file}")
    
    # Résumé final
    print("\n" + "=" * 70)
    print("📋 RÉSUMÉ")
    print("=" * 70)
    print(f"   Total features analysées: {len(results)}")
    print(f"   Features driftées: {len(drifted)}")
    print(f"   Taux de drift: {len(drifted)/len(results)*100:.1f}%")
    
    if len(drifted) / len(results) > 0.3:
        print("\n⚠️ CRITIQUE: Plus de 30% des features driftées!")
        print("   → Un ré-entraînement du modèle est fortement recommandé")
    elif len(drifted) / len(results) > 0.15:
        print("\n⚠️ AVERTISSEMENT: Plus de 15% des features driftées")
        print("   → Surveillance renforcée recommandée")
    else:
        print("\n✅ OK: Taux de drift acceptable")
    
    print("\n✅ Test KS terminé!")

if __name__ == "__main__":
    main()