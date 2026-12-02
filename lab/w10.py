import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("ccpp.csv")
X = df[["AT", "V", "AP", "RH"]].values
y = df["PE"].values

X_train, y_train = X[:7654], y[:7654]
X_test, y_test = X[7654:], y[7654:]

kf = KFold(n_splits=5, shuffle=False)
ks = [1, 3, 5, 10, 20, 50]

print("=== 5-Fold Cross-Validation (Training Set: 7,654 rows) ===")
for k in ks:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=k, metric="euclidean"))
    ])
    scores = -cross_val_score(pipe, X_train, y_train, cv=kf, scoring="neg_mean_absolute_error")
    print(f"k={k:2d} | CV MAE = {scores.mean():.2f} ± {scores.std():.2f} MW")

best_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsRegressor(n_neighbors=3, metric="euclidean"))
])
best_pipe.fit(X_train, y_train)

train_mae = mean_absolute_error(y_train, best_pipe.predict(X_train))
test_mae = mean_absolute_error(y_test, best_pipe.predict(X_test))

print("\n=== Final Model (k=3) ===")
print(f"Training MAE: {train_mae:.2f} MW")
print(f"Test MAE:     {test_mae:.2f} MW")
