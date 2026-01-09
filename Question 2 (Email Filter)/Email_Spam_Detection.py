import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import string
import os


# ==========================================
# 1. Data Loading and Processing
# ==========================================
def load_and_process_data(filename):
    print(f"\nLoading data from: {filename}")
    df = pd.read_csv(filename)


    X = df[['words', 'links', 'capital_words', 'spam_word_count']]
    y = df['is_spam']

    # Split Data: 70% Training, 30% Testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    return X_train, X_test, y_train, y_test, X.columns


# ==========================================
# 2. Model Training (Logistic Regression)
# ==========================================
def train_model(X_train, y_train, feature_names):
    print("Training Logistic Regression Model...")
    model = LogisticRegression()
    model.fit(X_train, y_train)


    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': model.coef_[0]
    })
    intercept = model.intercept_[0]

    print("\n--- Model Coefficients ---")
    print(coef_df)
    print(f"Intercept: {intercept:.4f}")

    return model, coef_df


# ==========================================
# 3. Model Validation
# ==========================================
def validate_model(model, X_test, y_test):
    print("\n--- Validation Results ---")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)

    return cm


# ==========================================
# 4. Email Classification Application Logic
# ==========================================
def extract_features(text):
    """
    Parses email text and extracts features to match the training data:
    [words, links, capital_words, spam_word_count]
    """

    translator = str.maketrans('', '', string.punctuation)
    clean_text = text.translate(translator)

    words_original = text.split()
    words_clean = clean_text.split()


    word_count = len(words_clean)


    link_count = sum(1 for w in words_original if 'http' in w.lower() or 'www' in w.lower() or '.com' in w.lower())


    cap_count = sum(1 for w in words_clean if w.isupper() and len(w) > 1)


    spam_keywords = ['free', 'win', 'winner', 'click', 'offer', 'prize',
                     'money', 'urgent', 'buy', 'now', 'guaranteed', 'cash']
    spam_cnt = sum(1 for w in words_clean if w.lower() in spam_keywords)

    return np.array([[word_count, link_count, cap_count, spam_cnt]])


def predict_email(model, text):
    features = extract_features(text)


    features_df = pd.DataFrame(features, columns=['words', 'links', 'capital_words', 'spam_word_count'])

    prediction = model.predict(features_df)[0]
    label = "SPAM" if prediction == 1 else "LEGITIMATE"
    return label, features


# ==========================================
# 5. Visualizations
# ==========================================
def generate_visualizations(cm, coef_df):
    print("\nGenerating Visualizations (Check popup windows)...")

    # Viz A: Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Legitimate', 'Spam'], yticklabels=['Legitimate', 'Spam'])
    plt.xlabel('Predicted Class')
    plt.ylabel('Actual Class')
    plt.title('Confusion Matrix Heatmap')
    plt.tight_layout()
    plt.show()


    plt.figure(figsize=(8, 6))
    sns.barplot(x='Coefficient', y='Feature', hue='Feature',
                data=coef_df.sort_values(by='Coefficient', ascending=False),
                palette='viridis', legend=False)
    plt.title('Feature Importance (Logistic Regression Coefficients)')
    plt.xlabel('Coefficient Value')
    plt.ylabel('Feature Name')
    plt.axvline(x=0, color='black', linestyle='--')
    plt.tight_layout()
    plt.show()


# ==========================================
# Main Execution Flow
# ==========================================
if __name__ == "__main__":
    print("=== Email Spam Detection Application ===")

    # 1. User Input for File Path
    X_train, X_test, y_train, y_test, feature_names = None, None, None, None, None

    while True:
        # Default filename suggestion
        default_file = 's_tsertsvadze25_58468.csv'
        prompt = f"Enter path to CSV file (press Enter for default: '{default_file}'): "

        file_path = input(prompt).strip()
        if file_path == "":
            file_path = default_file

        if os.path.exists(file_path):
            try:
                X_train, X_test, y_train, y_test, feature_names = load_and_process_data(file_path)
                break
            except Exception as e:
                print(f"Error reading file: {e}")
        else:
            print(f"Error: File '{file_path}' not found. Please try again.")

    # 2. Train and Validate
    model, coef_df = train_model(X_train, y_train, feature_names)
    cm = validate_model(model, X_test, y_test)

    # 3. Visualizations
    generate_visualizations(cm, coef_df)

    # 4. Run Hardcoded Report Tests (Requirement 5 & 6)
    print("\n--- Running Report Demonstration Tests ---")
    spam_demo = "CONGRATULATIONS WINNER! FREE CASH PRIZE. CLICK www.link1.com AND www.link2.com NOW. URGENT OFFER BUY NOW GUARANTEED WIN."
    legit_demo = "Hi John, attached is the report for the project. Let's discuss it during our meeting tomorrow at 10am. Best, Alex."

    print(f"1. Spam Demo Text: {spam_demo[:50]}...")
    label, _ = predict_email(model, spam_demo)
    print(f"   Prediction: {label}")

    print(f"2. Legit Demo Text: {legit_demo[:50]}...")
    label, _ = predict_email(model, legit_demo)
    print(f"   Prediction: {label}")

    # 5. Interactive User Check Loop
    print("\n==========================================")
    print("      INTERACTIVE EMAIL CHECKER")
    print("==========================================")

    while True:
        print("\nEnter the email text you want to classify.")
        user_text = input("(Type 'EXIT' to quit the program): ")

        if user_text.strip().upper() == 'EXIT':
            print("Exiting application. Goodbye!")
            break

        if user_text.strip() == "":
            continue

        label, feats = predict_email(model, user_text)


        print("-" * 40)
        print(f"PREDICTION: {label}")
        print("-" * 40)
        print(f"Statistics extracted:")
        print(f" > Word Count:      {feats[0][0]}")
        print(f" > Links Found:     {feats[0][1]}")
        print(f" > Capital Words:   {feats[0][2]}")
        print(f" > Spam Keywords:   {feats[0][3]}")
        print("-" * 40)