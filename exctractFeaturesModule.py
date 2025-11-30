import re
import pandas as pd

def extract_features(dataframe):
    features = []

    for idx, row in dataframe.iterrows():
        body = str(row['body']).strip().lower()
        subject = str(row['subject']).strip().lower()
        sender = str(row['sender']).strip().lower()
        receiver = str(row['receiver']).strip().lower()

        # 1. URL features
        has_url = int(row['urls'])

        # 2. Text length features
        body_length = len(body)
        subject_length = len(subject)

        # 3. Suspicious keyword features
        suspicious_keywords = [
            'password', 'login', 'verify', 'account', 'security', 'urgent',
            'immediately', 'confirm', 'bank', 'paypal', 'click', 'update',
            'limited', 'offer', 'free', 'winner', 'prize', 'selected',
            'lottery', 'winner', 'credit', 'card', 'social', 'security'
        ]

        keyword_count = sum(1 for keyword in suspicious_keywords if keyword in body or keyword in subject)

        # 4. Special character features
        special_chars = len(re.findall(r'[!$%&*()_+={}\[\]:;"\'<>,?/\\|~`]', body))

        # 5. Capitalization features
        uppercase_ratio = sum(1 for c in body if c.isupper()) / max(1, len(body))

        # 6. Domain features
        sender_has_domain = 1 if '@' in sender else 0
        receiver_has_domain = 1 if '@' in receiver else 0

        # 7. Numeric features (phishing emails often have numbers)
        digit_count = sum(c.isdigit() for c in body)

        features.append({
            'has_url': has_url,
            'body_length': body_length,
            'subject_length': subject_length,
            'keyword_count': keyword_count,
            'special_chars': special_chars,
            'uppercase_ratio': uppercase_ratio,
            'sender_has_domain': sender_has_domain,
            'receiver_has_domain': receiver_has_domain,
            'digit_count': digit_count
        })

    return pd.DataFrame(features)
