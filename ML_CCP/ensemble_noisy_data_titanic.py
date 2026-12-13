# Multi-Model Ensemble for Noisy Data Classification (Titanic)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

# show all columns when printing tables
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# load the data
df = pd.read_csv("titanic.csv")
print(df.shape)
print(df.head())

# missing values in each column (%)
missing = (df.isnull().sum() / len(df) * 100).sort_values()
print(missing.round(1))

plt.figure(figsize=(8, 4))
plt.barh(missing.index, missing.values)
plt.xlabel("Missing values (%)")
plt.title("Missing values in each column")
plt.show()

# outliers in age and fare
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].boxplot(df["age"].dropna())
ax[0].set_title("Age")
ax[1].boxplot(df["fare"].dropna())
ax[1].set_title("Fare")
plt.show()

# remove irrelevant columns (identifiers, mostly empty, or leak the answer)
df = df.drop(columns=["name", "ticket", "home.dest", "cabin", "boat", "body"])

# fill embarked and convert text columns to numbers
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
df["sex"] = df["sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["embarked"], drop_first=True, dtype=int)

# split into train and test data (80/20)
X = df.drop(columns=["survived"])
y = df["survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train = X_train.copy()
X_test = X_test.copy()
print(X_train.shape, X_test.shape)

# fill missing age and fare with the training median
for col in ["age", "fare"]:
    median = X_train[col].median()
    X_train[col] = X_train[col].fillna(median)
    X_test[col] = X_test[col].fillna(median)
print(X_train.isnull().sum().sum(), X_test.isnull().sum().sum())

# cap extreme fares at the 99th percentile of the training data
fare_before = X_train["fare"].copy()
cap = X_train["fare"].quantile(0.99)
X_train["fare"] = X_train["fare"].clip(upper=cap)
X_test["fare"] = X_test["fare"].clip(upper=cap)

fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].boxplot(fare_before)
ax[0].set_title("Fare before capping")
ax[1].boxplot(X_train["fare"])
ax[1].set_title("Fare after capping")
plt.show()

# feature selection: correlation between the features and survived
corr = pd.concat([X_train, y_train], axis=1).corr()

plt.figure(figsize=(7, 6))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        plt.text(j, i, round(corr.iloc[i, j], 2), ha="center", va="center", fontsize=7)
plt.title("Correlation heatmap")
plt.show()

# three models, each with StandardScaler (standardization) inside a pipeline
dt = make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=42))
nb = make_pipeline(StandardScaler(), GaussianNB())
svm = make_pipeline(StandardScaler(), SVC(random_state=42))

# 5-fold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "precision", "recall", "f1"]

cv_rows = []
for name, model in [("Decision Tree", dt), ("Naive Bayes", nb), ("SVM", svm)]:
    s = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True)
    cv_rows.append({"Model": name,
                    "Train accuracy": s["train_accuracy"].mean(),
                    "CV accuracy": s["test_accuracy"].mean(),
                    "CV precision": s["test_precision"].mean(),
                    "CV recall": s["test_recall"].mean(),
                    "CV F1": s["test_f1"].mean()})

print(pd.DataFrame(cv_rows).set_index("Model").round(3))

# pruning: try different max_depth values for the Decision Tree
depths = range(1, 16)
train_acc = []
cv_acc = []
for d in depths:
    tree = make_pipeline(StandardScaler(), DecisionTreeClassifier(max_depth=d, random_state=42))
    s = cross_validate(tree, X_train, y_train, cv=cv, scoring="accuracy", return_train_score=True)
    train_acc.append(s["train_score"].mean())
    cv_acc.append(s["test_score"].mean())

plt.figure(figsize=(7, 4))
plt.plot(depths, train_acc, marker="o", label="Training accuracy")
plt.plot(depths, cv_acc, marker="o", label="Cross-validation accuracy")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Effect of pruning on the Decision Tree")
plt.legend()
plt.show()

best_depth = depths[int(np.argmax(cv_acc))]
print("Best depth:", best_depth)

# pruned Decision Tree and Bagging (100 Decision Trees), with cross-validation
dt_pruned = make_pipeline(StandardScaler(), DecisionTreeClassifier(max_depth=best_depth, random_state=42))
bagging = make_pipeline(StandardScaler(),
                        BaggingClassifier(estimator=DecisionTreeClassifier(random_state=42),
                                          n_estimators=100, random_state=42))

for name, model in [("Decision Tree (pruned)", dt_pruned), ("Bagging (Decision Tree)", bagging)]:
    s = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True)
    cv_rows.append({"Model": name,
                    "Train accuracy": s["train_accuracy"].mean(),
                    "CV accuracy": s["test_accuracy"].mean(),
                    "CV precision": s["test_precision"].mean(),
                    "CV recall": s["test_recall"].mean(),
                    "CV F1": s["test_f1"].mean()})

cv_table = pd.DataFrame(cv_rows).set_index("Model").round(3)
print(cv_table)

# train every model and test it on the test data
all_models = {"Decision Tree": dt,
              "Decision Tree (pruned)": dt_pruned,
              "Naive Bayes": nb,
              "SVM": svm,
              "Bagging (Decision Tree)": bagging}

rows = []
predictions = {}
for name, model in all_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    rows.append({"Model": name,
                 "Accuracy": accuracy_score(y_test, y_pred),
                 "Precision": precision_score(y_test, y_pred),
                 "Recall": recall_score(y_test, y_pred),
                 "F1-score": f1_score(y_test, y_pred),
                 "Train accuracy": accuracy_score(y_train, model.predict(X_train))})

results = pd.DataFrame(rows).set_index("Model").round(3)
print(results)

# confusion matrix of each model
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.ravel()
for ax, (name, y_pred) in zip(axes, predictions.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["Died", "Survived"],
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(name)
axes[-1].axis("off")
plt.tight_layout()
plt.show()

# compare the models on the test data
results[["Accuracy", "Precision", "Recall", "F1-score"]].plot(kind="bar", figsize=(10, 4))
plt.ylim(0.6, 0.95)
plt.ylabel("Score")
plt.title("Model comparison on the test data")
plt.xticks(rotation=20)
plt.legend(loc="upper center", ncol=4)
plt.show()

# overfitting: train vs cross-validation vs test accuracy
overfit = pd.DataFrame({"Train accuracy": results["Train accuracy"],
                        "CV accuracy": cv_table["CV accuracy"],
                        "Test accuracy": results["Accuracy"]}).loc[results.index]
overfit["Gap (train - test)"] = (overfit["Train accuracy"] - overfit["Test accuracy"]).round(3)
print(overfit)

overfit[["Train accuracy", "CV accuracy", "Test accuracy"]].plot(kind="bar", figsize=(10, 4))
plt.ylim(0.6, 1.0)
plt.ylabel("Accuracy")
plt.title("Training vs cross-validation vs test accuracy")
plt.xticks(rotation=20)
plt.show()

# feature importance of the pruned Decision Tree
importance = pd.Series(dt_pruned[-1].feature_importances_, index=X_train.columns).sort_values()
print(importance.round(3))

plt.figure(figsize=(7, 4))
plt.barh(importance.index, importance.values)
plt.xlabel("Importance")
plt.title("Feature importance (pruned Decision Tree)")
plt.show()
