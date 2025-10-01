import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def cluster_drugs(input_path="/Users/pradnyakamble/Desktop/COLLEGE VS CODES AND JUPYTER DATA/AI DRUG GIT/drug dataset (2).xlsx", output_path="results/clustered_drugs.csv"):
   
    df = pd.read_excel(input_path)

    # Select numerical features for clustering
    features = ["Molecular Weight", "LogP", "H-bond Donors", "H-bond Acceptors",
                "Physiological Charge", "Bioavailability", "Pka (ACID)"]
    X = df[features]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # KMeans clustering
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    # Save results
    df.to_csv(output_path, index=False)
    print(f"✅ Clustered data saved to {output_path}")
    return df

if __name__ == "__main__":
    clustered_df = cluster_drugs()
    print(clustered_df.head())
