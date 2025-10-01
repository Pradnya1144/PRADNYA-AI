# --- Step 1: Import Libraries ---
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- Step 2: Load Dataset ---
df = pd.read_excel('/Users/pradnyakamble/Desktop/COLLEGE VS CODES AND JUPYTER DATA/AI DRUG GIT/drug dataset (2).xlsx')
print(df.head())

# --- Step 3: Data Cleaning ---
print(df.isnull().sum())
df.drop_duplicates(inplace=True)

# --- Step 4: Exploration & Visualization ---
plt.hist(df['Molecular Weight'], bins=15)
plt.title('Molecular Weight Distribution')
plt.xlabel('Molecular Weight')
plt.ylabel('Frequency')
plt.savefig('molecular_weight_distribution.png')
plt.close()

# --- Step 5: Rule of Five Analysis ---
drug_like = df[df['Rule of Five']=='YES']
print(f'Drug-like molecules: {len(drug_like)}')

# --- Step 6: Resistance-Related & Synthesis Feasibility ---
def synthesis_feasibility(row):
    if row['Molecular Weight'] < 500 and row['H-bond Donors'] < 5 and row['H-bond Acceptors'] < 10:
        return 'High'
    return 'Low'
df['Synthesis Feasibility'] = df.apply(synthesis_feasibility, axis=1)
print(df[['Drug Name', 'Synthesis Feasibility']].head())

# --- Step 7: Predictive Modeling (Bioavailability) ---
X = df[['Molecular Weight', 'LogP', 'H-bond Donors', 'H-bond Acceptors']]
y = df['Bioavailability']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f'Bioavailability model accuracy: {accuracy_score(y_test, y_pred):.2f}')
