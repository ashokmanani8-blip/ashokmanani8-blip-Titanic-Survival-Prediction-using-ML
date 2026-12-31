# Titanic Survival Prediction and EDA

A Streamlit app that explores the Titanic dataset and predicts passenger survival with a Random Forest.

## How to run
1. Install Python 3.12 from python.org (on Windows, tick "Add Python to PATH").
2. Unzip the project and open a terminal inside the folder (the one containing app.py).
3. Install the libraries:

       python -m pip install -r requirements.txt

4. Start the app:

       python -m streamlit run app.py

5. Your browser opens at http://localhost:8501. Press Ctrl+C in the terminal to stop.

On macOS or Linux, use `python3` instead of `python`.

## Files
- app.py: Streamlit interface
- core.py: preprocessing, feature selection, model, metrics and charts
- style.css and .streamlit/config.toml: visual design
- titanic.csv: dataset
- requirements.txt: required libraries
- screenshots/: app and chart images
- Project_Report.docx: project report

## App tabs
Dataset, EDA, Model performance, Predict.

## Test results (80/20 split)
Accuracy 81.0%, Precision 87.2%, Recall 59.4%, F1-score 70.7%.

## Deploy
Upload the folder contents to a public GitHub repository, then on share.streamlit.io choose Create app, set the main file to app.py and Python to 3.12.

## Common problems
- "python is not recognized": reinstall Python with "Add Python to PATH" ticked, or try `py` instead of `python`.
- "titanic.csv not found": run the command from inside the project folder.
