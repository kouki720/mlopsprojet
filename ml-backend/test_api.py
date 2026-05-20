# test_api.py
import requests
import json

API_URL = "http://localhost:1234/invocations"

# Les colonnes du modèle (SANS log_price et SANS price_usd)
columns = [
    "manufacturer_name", "model_name", "color", "odometer_value", "year_produced",
    "engine_has_gas", "engine_capacity", "body_type", "has_warranty", "duration_listed",
    "car_age", "km_per_year", "luxury_brand_flag",
    "transmission_mechanical", "engine_fuel_electric", "engine_fuel_gas", "engine_fuel_gasoline",
    "engine_fuel_hybrid-diesel", "engine_fuel_hybrid-petrol", "engine_type_electric",
    "engine_type_gasoline", "state_new", "state_owned", "drivetrain_front", "drivetrain_rear"
]

# 3 exemples de voitures
data = [
    [8.4047, 8.4859, 8.3271, 300000, 2002, False, 2.2, 8.0828, False, 104,
     24, 12000.0, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
    [8.2921, 7.2295, 7.9505, 270000, 1993, False, 2.3, 8.0828, False, 1,
     33, 7941.18, 1, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
    [8.2967, 8.8661, 8.6170, 146000, 2007, False, 2.0, 9.1062, False, 57,
     19, 7300.0, 0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
]

payload = {
    "dataframe_split": {
        "columns": columns,
        "data": data
    }
}

print("=" * 50)
print("🚀 TEST API MLflow Serving")
print("=" * 50)
print(f"URL: {API_URL}")

try:
    response = requests.post(API_URL, json=payload)
    
    if response.status_code == 200:
        print("\n✅ Succès!")
        result = response.json()
        predictions = result.get("predictions", [])
        
        print("\n📊 PRÉDICTIONS:")
        print("-" * 40)
        for i, pred in enumerate(predictions):
            # Format sans virgule, juste le nombre
            print(f"Voiture {i+1}: ${pred:.0f}")
    else:
        print(f"\n❌ Erreur {response.status_code}")
        print(response.text)
        
except requests.exceptions.ConnectionError:
    print("\n❌ Erreur: Impossible de se connecter!")
    print("   Vérifiez que le serveur MLflow est lancé")
except Exception as e:
    print(f"\n❌ Erreur: {e}")