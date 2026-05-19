export const DATASETS = [
  { id: 'iris_v3', name: 'iris_v3.csv', rows: 150, features: 4, classes: 3, maxPrice: 500 },
  { id: 'titanic', name: 'titanic.csv', rows: 891, features: 11, classes: 2, maxPrice: 300 },
  { id: 'boston_housing', name: 'boston_housing.csv', rows: 506, features: 13, classes: null, maxPrice: 800 },
  { id: 'wine_quality', name: 'wine_quality.csv', rows: 1599, features: 12, classes: 6, maxPrice: 1200 },
];

export const VISUALIZATION_TYPES = [
  { id: 'histogram', label: 'Histogramme', icon: '▦', description: 'Distribution des valeurs par colonne' },
  { id: 'correlation', label: 'Matrice de corrélation', icon: '⊞', description: 'Corrélations entre toutes les features' },
  { id: 'boxplot', label: 'Box Plot', icon: '⊡', description: 'Distribution et outliers par feature' },
  { id: 'scatter', label: 'Scatter Plot', icon: '⁘', description: 'Nuage de points entre 2 variables' },
  { id: 'heatmap', label: 'Heatmap', icon: '▨', description: 'Carte de chaleur des données' },
  { id: 'pairplot', label: 'Pair Plot', icon: '⊟', description: 'Matrice de scatter plots croisés' },
];

export const MODELS = [
  {
    id: 'xgboost', name: 'XGBoost', short: 'XGB', color: '#22C55E',
    description: 'Gradient boosting puissant. Gère les valeurs manquantes nativement.',
    type: 'classification',
    params: [
      { key: 'n_estimators', label: 'n_estimators', min: 10, max: 500, step: 10, default: 100 },
      { key: 'learning_rate', label: 'learning_rate', min: 0.01, max: 1, step: 0.01, default: 0.1 },
      { key: 'max_depth', label: 'max_depth', min: 1, max: 15, step: 1, default: 6 },
    ],
  },
  {
    id: 'random_forest', name: 'Random Forest', short: 'RF', color: '#6366F1',
    description: 'Ensemble d\'arbres de décision. Robuste, peu sensible aux outliers.',
    type: 'classification',
    params: [
      { key: 'n_estimators', label: 'n_estimators', min: 10, max: 500, step: 10, default: 100 },
      { key: 'max_depth', label: 'max_depth', min: 1, max: 30, step: 1, default: 8 },
    ],
  },
  {
    id: 'knn', name: 'KNN', short: 'KNN', color: '#F59E0B',
    description: 'K plus proches voisins. Simple, sensible à l\'échelle des features.',
    type: 'classification',
    params: [{ key: 'n_neighbors', label: 'n_neighbors (k)', min: 1, max: 30, step: 1, default: 5 }],
  },
  {
    id: 'svm', name: 'SVM', short: 'SVM', color: '#EF4444',
    description: 'Support Vector Machine. Performant en haute dimension.',
    type: 'classification',
    params: [
      { key: 'C', label: 'C (régularisation)', min: 0.01, max: 10, step: 0.01, default: 1 },
      { key: 'gamma', label: 'gamma', min: 0.001, max: 1, step: 0.001, default: 0.1 },
    ],
  },
];

export const EXPERIMENTS = [
  { id: 14, models: ['XGB', 'RF', 'KNN'], accuracy: 94.3, f1: 0.941, duration: '1.8s', active: true },
  { id: 13, models: ['RF'], accuracy: 92.1, f1: 0.918, duration: '0.9s', active: false },
  { id: 12, models: ['KNN'], accuracy: 87.4, f1: 0.871, duration: '0.3s', active: false },
];

export const DATASET_PREVIEW = [
  { sepal_len: 5.1, sepal_w: 3.5, petal_len: 1.4, petal_w: 0.2, class: 'setosa' },
  { sepal_len: 7.0, sepal_w: 3.2, petal_len: 4.7, petal_w: 1.4, class: 'versicolor' },
  { sepal_len: 6.3, sepal_w: 3.3, petal_len: 6.0, petal_w: 2.5, class: 'virginica' },
  { sepal_len: 4.9, sepal_w: 3.0, petal_len: 1.4, petal_w: 0.2, class: 'setosa' },
  { sepal_len: 6.7, sepal_w: 3.1, petal_len: 4.4, petal_w: 1.4, class: 'versicolor' },
];

export const CONFUSION_MATRIX = [[50,0,0],[0,47,3],[0,2,48]];

export const ROC_DATA = [
  { fpr: 0, tpr_xgb: 0, tpr_rf: 0, tpr_knn: 0 },
  { fpr: 0.05, tpr_xgb: 0.72, tpr_rf: 0.68, tpr_knn: 0.55 },
  { fpr: 0.1, tpr_xgb: 0.85, tpr_rf: 0.82, tpr_knn: 0.70 },
  { fpr: 0.2, tpr_xgb: 0.92, tpr_rf: 0.90, tpr_knn: 0.82 },
  { fpr: 0.4, tpr_xgb: 0.96, tpr_rf: 0.95, tpr_knn: 0.91 },
  { fpr: 1.0, tpr_xgb: 1, tpr_rf: 1, tpr_knn: 1 },
];

export const BAR_DATA = [
  { name: 'XGBoost', accuracy: 94.3, f1: 94.1, color: '#22C55E' },
  { name: 'Random Forest', accuracy: 92.1, f1: 91.8, color: '#6366F1' },
  { name: 'KNN', accuracy: 87.4, f1: 87.1, color: '#F59E0B' },
  { name: 'SVM', accuracy: 85.0, f1: 84.8, color: '#EF4444' },
];
