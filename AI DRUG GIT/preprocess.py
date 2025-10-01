#3. src/preprocess.py
import pandas as pd

def load_data(path="/Users/pradnyakamble/Desktop/COLLEGE VS CODES AND JUPYTER DATA/AI DRUG GIT/drug dataset (2).xlsx"):
   
    df = pd.read_excel(path)
    # Drop rows with missing values
    df = df.dropna()
    print("Dataset Loaded Successfully!")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    return df

if __name__ == "__main__":
    df = load_data()
    print(df.head())
