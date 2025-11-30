from exctractFeaturesModule import extract_features
from trainModelModule import start_training
from evaluationModule import evaluation

"""
Predict labels for new emails using the trained model.

Assumptions:
- new_emails_df is a pandas DataFrame with the same structure as the training dataset.
- Columns required: 'body', 'subject', 'sender', 'receiver', 'urls'.
- Text preprocessing (strip, lowercase) will be handled by extract_features.
- 'urls' column is binary (0 or 1).
"""
def predict_new_emails(new_emails_df):

    new_features = extract_features(new_emails_df)

    # Handle potential NaN values in new data
    new_features = new_features.fillna(0)

    return model.predict(new_features)

# Train model
model, X_train, X_test, y_train, y_test, X, y = start_training("TREC-06_dataset-v2.csv")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model's accuracy
evaluation(model, X, y, y_test, y_pred)
