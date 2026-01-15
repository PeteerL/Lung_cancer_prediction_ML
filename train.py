import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('lung_cancer.csv')
# separam datele (X = intrebari, y = raspunsuri)
X = df.drop('lung_cancer_risk', axis=1)
y = df['lung_cancer_risk']

# antrenam modelul
print("🔄 Antrenam modelul...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# salvam modelul intr-un fisier .sav
filename = 'lung_cancer_model.sav'
pickle.dump(model, open(filename, 'wb')) #write binary

print(f" Succes! Modelul a fost salvat ca '{filename}'.")