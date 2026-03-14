def save_model(model, filepath):
    import joblib
    joblib.dump(model, filepath)

def load_model(filepath):
    import joblib
    return joblib.load(filepath)