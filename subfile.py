import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from functools import partial

NUM = ["Age", "SibSp", "Parch", "Fare"]
CAT = ["Pclass", "Sex", "Embarked"]

def load():
    return pd.read_csv("titanic.csv").drop_duplicates()

def train(df):
    Xtr, Xte, ytr, yte = train_test_split(df[NUM + CAT], df.Survived, test_size=0.2,
                                          stratify=df.Survived, random_state=42)
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CAT)])
    model = Pipeline([("prep", prep),
        ("select", SelectKBest(partial(mutual_info_classif, random_state=42), k=8)),
        ("rf", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=2, random_state=42))])
    model.fit(Xtr, ytr)
    p = model.predict(Xte)
    metrics = {n: f(yte, p) for n, f in [("Accuracy", accuracy_score), ("Precision", precision_score),
                                         ("Recall", recall_score), ("F1-score", f1_score)]}
    names = model["prep"].get_feature_names_out()
    scores = pd.Series(model["select"].scores_, names).sort_values(ascending=False)
    chosen = [n.split("__")[1] for n in names[model["select"].get_support()]]
    return model, metrics, confusion_matrix(yte, p), scores, chosen

def figures(df):
    sns.set_theme(style="white", palette=["#14283D", "#9E2B25", "#8A9BAA"], rc={"axes.spines.top": False, "axes.spines.right": False})
    out = {}
    def new(name):
        fig, ax = plt.subplots(figsize=(6, 3.5)); out[name] = fig; return ax
    sns.histplot(df.Age.dropna(), bins=30, kde=True, ax=new("Age distribution"))
    sns.histplot(df.Fare, bins=40, ax=new("Fare distribution"))
    sns.barplot(df, x="Sex", y="Survived", errorbar=None, color="#14283D", ax=new("Survival rate by gender"))
    sns.barplot(df, x="Pclass", y="Survived", errorbar=None, color="#14283D", ax=new("Survival rate by class"))
    sns.heatmap(df[["Survived", "Pclass"] + NUM].corr(), annot=True, fmt=".2f", cmap="RdBu_r", ax=new("Correlation heatmap"))
    for f in out.values(): f.tight_layout()
    return out

def cm_figure(cm):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=["Died", "Survived"], yticklabels=["Died", "Survived"])
    ax.set(xlabel="Predicted", ylabel="Actual"); fig.tight_layout()
    return fig
