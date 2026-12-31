import streamlit as st, pandas as pd
import core

st.set_page_config(page_title="Titanic Survival", page_icon="🚢", layout="wide")
st.html(f"<style>{open('style.css').read()}</style>")
st.html('<div class="hero"><h1>Titanic passenger survival</h1><p>Explore who survived the sinking of April 1912, see how well a Random Forest predicts it, and test a passenger of your own.</p></div>')

@st.cache_resource
def setup():
    df = core.load()
    return df, *core.train(df), core.figures(df)

df, model, metrics, cm, scores, chosen, figs = setup()
data, eda, perf, pred = st.tabs(["Dataset", "EDA", "Model performance", "Predict"])

with data:
    a, b, c = st.columns(3)
    a.metric("Rows", df.shape[0]); b.metric("Columns", df.shape[1]); c.metric("Survival rate", f"{df.Survived.mean():.1%}")
    st.dataframe(df.head())
    st.subheader("Data types and missing values")
    st.dataframe(pd.DataFrame({"Type": df.dtypes.astype(str), "Missing": df.isna().sum()}))
    st.subheader("Statistical summary"); st.dataframe(df.describe())
with eda:
    cols = st.columns(2)
    for i, (name, fig) in enumerate(figs.items()):
        cols[i % 2].subheader(name); cols[i % 2].pyplot(fig)
with perf:
    for col, (k, v) in zip(st.columns(4), metrics.items()):
        col.metric(k, f"{v:.1%}")
    a, b = st.columns(2)
    a.subheader("Confusion matrix"); a.pyplot(core.cm_figure(cm))
    b.subheader("Mutual information scores"); b.bar_chart(scores)
    b.write("Selected features: " + ", ".join(chosen))
with pred:
    a, b = st.columns(2)
    row = {"Pclass": a.selectbox("Passenger class", [1, 2, 3], index=2),
           "Sex": a.selectbox("Sex", ["male", "female"], format_func=str.title),
           "Age": a.slider("Age", 0, 80, 30),
           "SibSp": b.number_input("Siblings/spouses aboard", 0, 8, 0),
           "Parch": b.number_input("Parents/children aboard", 0, 6, 0),
           "Fare": b.number_input("Ticket fare (£)", 0.0, 520.0, 15.0),
           "Embarked": b.selectbox("Port of boarding", ["S", "C", "Q"], format_func={"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}.get)}
    if st.button("Predict survival", type="primary"):
        p = model.predict_proba(pd.DataFrame([row]))[0, 1]
        label, colour = ("Likely to survive", "#1F6F54") if p >= 0.5 else ("Unlikely to survive", "#9E2B25")
        st.html(f'<div class="ticket" style="--c:{colour}"><div><div class="big">{label}</div>Class {row["Pclass"]}, {row["Sex"]}, age {row["Age"]}</div>'
                f'<div class="odds"><div class="big">{p:.0%}</div>estimated chance of survival</div></div>')
