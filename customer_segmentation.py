import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Read dataset
df = pd.read_csv("Mall_Customers.csv")

# Remove rows with missing values
df = df.dropna()

# Select features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Create KMeans model
kmeans = KMeans(n_clusters=5, random_state=42)

# Predict clusters
df['Cluster'] = kmeans.fit_predict(X)

# Print first 5 rows
print(df.head())

# Save output
df.to_csv("Customer_Segmentation_Output.csv", index=False)

print("Customer segmentation completed successfully!")

