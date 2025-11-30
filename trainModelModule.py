import pandas as pd
from exctractFeaturesModule import extract_features
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


def start_training(dataset_path):
    # Load the dataset with proper error handling
    try:
        # Try reading with low_memory=False first
        df = pd.read_csv(dataset_path, low_memory=False)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        # If that fails, try reading with specific dtype for problem columns
        df = pd.read_csv(dataset_path, dtype={'label': str})

    # Data cleaning and preparation
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # Check the label column
    print("Unique values in label column:", df['label'].unique())
    print("Label value counts:")
    print(df['label'].value_counts())

    # Fill NaN values in text columns with empty strings
    df['body'] = df['body'].fillna('')
    df['subject'] = df['subject'].fillna('')
    df['sender'] = df['sender'].fillna('')
    df['receiver'] = df['receiver'].fillna('')
    df['urls'] = df['urls'].fillna(0).astype(int)

    # Extracting features
    feature_df = extract_features(df)

    print("Feature dataframe shape:", feature_df.shape)
    print("Feature columns:", feature_df.columns.tolist())

    # Prepare data for training
    X = feature_df
    y = df['label']

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("Data split successfully!")


    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    print("\nModel training completed successfully!")

    return model, X_train, X_test, y_train, y_test, X, y
