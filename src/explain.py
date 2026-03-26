import shap
import pickle

model = pickle.load(open("models/model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

def explain_prediction(text):
    explainer = shap.Explainer(model)
    vec = vectorizer.transform([text])
    shap_values = explainer(vec)

    return shap_values