import os
import numpy as np
import pandas as pd

os.makedirs("dataset", exist_ok=True)
np.random.seed(42)

cars = [
    ("Suzuki Alto", 660, 18.0),
    ("Suzuki Wagon R", 1000, 22.0),
    ("Suzuki Cultus", 1000, 24.0),
    ("Toyota Corolla GLi", 1300, 35.0),
    ("Toyota Corolla Altis", 1600, 44.0),
    ("Honda City", 1300, 34.0),
    ("Honda Civic", 1800, 52.0),
    ("Kia Sportage", 2000, 68.0),
    ("Toyota Fortuner", 2700, 115.0)
]

cities = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad"]
transmissions = ["Manual", "Automatic"]
fuel_types = ["Petrol", "Hybrid"]

rows = []
for _ in range(1000):
    car_name, engine_cc, base_price = cars[np.random.randint(0, len(cars))]
    year = np.random.randint(2012, 2026)
    age = 2026 - year
    mileage = int(age * np.random.uniform(9000, 18000) + np.random.randint(1000, 10000))
    city = np.random.choice(cities)
    transmission = "Automatic" if engine_cc >= 1600 else np.random.choice(transmissions)
    fuel = "Hybrid" if (engine_cc >= 1500 and np.random.rand() > 0.7) else "Petrol"

    # Realistic PKR Price calculation (in Lakhs)
    price = base_price + (year - 2018) * 1.8 - (mileage / 100000.0) * 3.5
    if transmission == "Automatic":
        price += 2.5
    if fuel == "Hybrid":
        price += 4.0
    if city in ["Islamabad", "Lahore"]:
        price += 0.8

    fair_price = round(max(price + np.random.normal(0, 1.2), 8.5), 2)

    # Simulated Asking Price & Deal Label (1 = Good Deal, 0 = Overpriced)
    asking_factor = np.random.uniform(0.88, 1.15)
    asking_price = round(fair_price * asking_factor, 2)
    is_good_deal = 1 if asking_price <= fair_price * 1.02 else 0

    rows.append([
        car_name, year, mileage, engine_cc, city,
        transmission, fuel, fair_price, asking_price, is_good_deal
    ])

df = pd.DataFrame(rows, columns=[
    "car_model", "year", "mileage", "engine_cc", "city",
    "transmission", "fuel_type", "fair_price_lakhs", "asking_price_lakhs", "good_deal"
])

df.to_csv("dataset/pakwheels_used_cars.csv", index=False)
print("Dataset created successfully: dataset/pakwheels_used_cars.csv (1000 rows)")