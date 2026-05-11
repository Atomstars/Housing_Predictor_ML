# --- STEP 0: IMPORTING THE TOOLS ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

print("Engine Booted Up. Ready for Phase 1.")

# --- PHASE 1: LINEAR REGRESSION (Padur Real Estate) ---
print("\n--- Booting Phase 1: Linear Regression ---")

# 1. The Data (The 'Glued' Dots)
sqft_X = np.array([1000, 1200, 1500, 1800, 2000]).reshape(-1, 1) 
rent_Y = np.array([20000, 25000, 32000, 40000, 45000])

# 2. The Architecture & Training
engine_model = LinearRegression()
engine_model.fit(sqft_X, rent_Y) 

# Predict the rent for a brand new 1600 sqft apartment
new_apartment = np.array([[1600]])
predicted_price = engine_model.predict(new_apartment)
print(f"AI Prediction for 1600 sqft in Padur: ₹{predicted_price[0]:,.2f}")

# 3. The Visualization 
plt.figure(figsize=(8, 5))
plt.scatter(sqft_X, rent_Y, color='blue', s=50, label='Actual Padur Apartments')
plt.plot(sqft_X, engine_model.predict(sqft_X), color='red', linewidth=2, label='Optimal Regression Line')

plt.title('Padur Apartment Rent vs. Square Footage')
plt.xlabel('Square Footage (X)')
plt.ylabel('Monthly Rent in INR (Y)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# --- PHASE 2: LOGISTIC REGRESSION (Anna Nagar 3 BHKs) ---
from sklearn.linear_model import LogisticRegression

print("\n--- Booting Phase 2: Logistic Regression ---")

# 1. The Data: Asking Price in Lakhs (X) vs. Sold in 30 Days (Y: 1=Yes, 0=No)
# Logic: Cheaper apartments sell fast. Expensive ones sit on the market.
price_X = np.array([80, 90, 100, 110, 120, 130, 140, 150]).reshape(-1, 1)
sold_Y = np.array([1, 1, 1, 1, 0, 0, 0, 0]) # 1 = Sold, 0 = Not Sold

# 2. The Architecture & Training
logistic_model = LogisticRegression()
logistic_model.fit(price_X, sold_Y)

# Let's predict a new 3 BHK priced right on the edge at 115 Lakhs
new_3bhk = np.array([[115]])
# .predict_proba() gives us the exact percentage from the Sigmoid squisher
sell_prob = logistic_model.predict_proba(new_3bhk)[0][1] 
print(f"AI Prediction for 115 Lakhs 3 BHK: {sell_prob*100:.1f}% chance of selling in 30 days")

# 3. The Visualization
plt.figure(figsize=(8, 5))
# Plot the actual historical data points (0 or 1)
plt.scatter(price_X, sold_Y, color='green', s=50, label='Historical 3 BHKs (1=Sold, 0=Not)')

# To draw the S-curve smoothly, we generate 300 tiny data points between 70 and 160 Lakhs
smooth_X = np.linspace(70, 160, 300).reshape(-1, 1)
curve_Y = logistic_model.predict_proba(smooth_X)[:, 1] 

# Plot the magic squisher curve
plt.plot(smooth_X, curve_Y, color='purple', linewidth=2, label='Logistic S-Curve')
plt.axhline(0.5, color='gray', linestyle='--', label='50% Decision Boundary')

plt.title('Anna Nagar 3 BHK: Asking Price vs. Sell Probability')
plt.xlabel('Asking Price in Lakhs (X)')
plt.ylabel('Probability of Selling in 30 Days (Y)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# --- PHASE 3: SUPPORT VECTOR MACHINES (The Donut Problem) ---
from sklearn.svm import SVC
from sklearn.datasets import make_circles

print("\n--- Booting Phase 3: Support Vector Machines ---")

# 1. The Data: We generate a perfect "Donut" of apartments
# X = [Latitude, Longitude], Y = 1 (Premium Center), 0 (Standard Outer Ring)
map_X, class_Y = make_circles(n_samples=300, factor=0.3, noise=0.05, random_state=42)

# 2. The Architecture & Training
# We explicitly tell the SVM to use the Radial Basis Function ('rbf') Kernel!
svm_model = SVC(kernel='rbf', gamma='auto')
svm_model.fit(map_X, class_Y)

# 3. The Visualization
plt.figure(figsize=(8, 8))

# Plot the Premium (Red) and Standard (Blue) apartments
plt.scatter(map_X[class_Y == 0][:, 0], map_X[class_Y == 0][:, 1], color='blue', label='Standard (Outer Ring)')
plt.scatter(map_X[class_Y == 1][:, 0], map_X[class_Y == 1][:, 1], color='red', label='Premium (Center)')

# Magic to draw the circular boundary the SVM calculated
ax = plt.gca()
xlim = ax.get_xlim()
ylim = ax.get_ylim()
xx = np.linspace(xlim[0], xlim[1], 30)
yy = np.linspace(ylim[0], ylim[1], 30)
YY, XX = np.meshgrid(yy, xx)
xy = np.vstack([XX.ravel(), YY.ravel()]).T
Z = svm_model.decision_function(xy).reshape(XX.shape)

# Draw the boundary contour line
ax.contour(XX, YY, Z, colors='k', levels=[0], alpha=0.5, linestyles=['-'])

plt.title('SVM Classification using RBF Kernel (The Donut Problem)')
plt.xlabel('Map X Coordinate')
plt.ylabel('Map Y Coordinate')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()
# --- Let's actually use the SVM to predict a new apartment! ---
# A new apartment pops up at coordinates (0.1, -0.1) - right near the center.
new_location = [[0.1, -0.1]]
prediction = svm_model.predict(new_location)

print("\n--- Phase 3 Prediction ---")
if prediction[0] == 1:
    print("AI Prediction: This new apartment is a PREMIUM property.")
else:
    print("AI Prediction: This new apartment is a STANDARD property.")

# --- PHASE 4: DECISION TREES & RANDOM FORESTS (Interpretable Rules) ---
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

print("\n--- Booting Phase 4: Random Forest (Bagging) ---")

# 1. The Data: Features = [SqFt, Age in Years]. Target = 1 (Good Investment), 0 (Bad)
# Logic: Big and new is Good. Small and old is Bad.
tree_X = np.array([
    [1600, 2], [1800, 1], [2000, 5],  # Big/New (Good)
    [900, 15], [1000, 20], [800, 10], # Small/Old (Bad)
    [1500, 15], [1100, 2]             # Mixed border cases
])
invest_Y = np.array([1, 1, 1, 0, 0, 0, 0, 1])

# 2. The Architecture & Training
# We build a Forest of 100 individual decision trees!
forest_model = RandomForestClassifier(n_estimators=100, random_state=42)
forest_model.fit(tree_X, invest_Y)

# 3. Using the Forest to vote on a new apartment (1200 SqFt, 8 years old)
new_property = np.array([[1200, 8]])
forest_vote = forest_model.predict(new_property)
confidence = forest_model.predict_proba(new_property)[0]

print(f"\n--- Phase 4 Prediction for 1200 SqFt, 8 Years Old ---")
if forest_vote[0] == 1:
    print(f"Random Forest Vote: GOOD INVESTMENT (Confidence: {confidence[1]*100}%)")
else:
    print(f"Random Forest Vote: POOR INVESTMENT (Confidence: {confidence[0]*100}%)")

# --- PHASE 5: MULTI-LAYER NEURAL NETWORK (The Skyscraper) ---
from sklearn.neural_network import MLPClassifier

print("\n--- Booting Phase 5: Neural Network (Hidden Layers) ---")

# 1. The Data: [SqFt, Age, Distance to Metro in km, Gym Access (1/0)]
nn_X = np.array([
    [1500, 2, 0.5, 1], [1800, 5, 1.2, 1], [900, 15, 5.0, 0], 
    [1100, 10, 2.0, 1], [2000, 1, 0.1, 1], [800, 20, 8.0, 0]
])

# The Boss / The Answer Key: 1 = Premium Lifestyle, 0 = Standard
lifestyle_Y = np.array([1, 1, 0, 0, 1, 0])

# 2. The Architecture (The Skyscraper)
# hidden_layer_sizes=(10, 10, 10) means 3 hidden layers, with 10 Neurons on each layer!
# max_iter=1000 gives it exactly 1,000 loops to run Gradient Descent and fix the wires.
brain_model = MLPClassifier(hidden_layer_sizes=(10, 10, 10), activation='relu', max_iter=1000, random_state=42)

# Training the brain!
brain_model.fit(nn_X, lifestyle_Y)

# 3. Predicting a brand new, complex apartment
# A 1400 SqFt place, 4 years old, 1.5km from Metro, with a Gym (1)
mystery_apartment = np.array([[1400, 4, 1.5, 1]])
nn_prediction = brain_model.predict(mystery_apartment)
nn_confidence = brain_model.predict_proba(mystery_apartment)[0]

print("\n--- Phase 5 Neural Network Prediction ---")
if nn_prediction[0] == 1:
    print(f"The Neural Network predicts: PREMIUM LIFESTYLE (Confidence: {nn_confidence[1]*100:.1f}%)")
else:
    print(f"The Neural Network predicts: STANDARD LIFESTYLE (Confidence: {nn_confidence[0]*100:.1f}%)")
    
print("\n=== CHENNAI PROPERTY INTELLIGENCE ENGINE COMPLETE ===")