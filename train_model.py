import numpy as np  # type: ignore
from sklearn.linear_model import LogisticRegression  # type: ignore
from sklearn.ensemble import RandomForestClassifier  # type: ignore
from sklearn.naive_bayes import MultinomialNB  # type: ignore
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # type: ignore
try:
    from preprocess_dataset import preprocess_dna_data  # type: ignore
except ImportError:
    print("Error: Could not import preprocess_dataset.py. Make sure it's in the same folder.")
    exit(1)

def print_evaluation(model, X_test, y_test, title):
    print(f"\n=============================================")
    print(f" {title} ")
    print(f"=============================================")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy * 100:.2f}%\n")
    
    target_names = ['Chimpanzee', 'Dog', 'Human'] 
    print(classification_report(y_test, y_pred, target_names=target_names))

def train_and_evaluate():
    # Keep k=4 and use CountVectorizer as it historically performed slightly better for this dataset
    k = 4
    print("--- Preprocessing Data (k=4) ---")
    # Now unpacking 5 variables to explicitly grab the vectorizer instance as well
    X_train, X_test, y_train, y_test, vectorizer = preprocess_dna_data(k=k, use_tfidf=False)
    
    # Model 1: Logistic Regression
    print("\nTraining Logistic Regression...")
    lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    print_evaluation(lr_model, X_test, y_test, "MODEL: LOGISTIC REGRESSION")
    
    # Model 2: Naive Bayes
    print("\nTraining Naive Bayes...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    print_evaluation(nb_model, X_test, y_test, "MODEL: NAIVE BAYES")

    # Model 3: Random Forest
    print("\nTraining Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=15, 
        class_weight='balanced', 
        random_state=42,
        n_jobs=-1 
    )
    rf_model.fit(X_train, y_train)
    print_evaluation(rf_model, X_test, y_test, "MODEL: RANDOM FOREST")
    
    # Extract and evaluate feature importances specific to the Random Forest model
    print("\n=============================================")
    print(" TOP 10 MOST IMPORTANT DNA K-MERS (FEATURES) ")
    print("=============================================")
    feature_names = vectorizer.get_feature_names_out()
    importances = rf_model.feature_importances_
    
    # Sort indices in descending order by importance, then grab the top 10 positions
    top_indices = np.argsort(importances)[::-1][:10]
    
    for i in top_indices:
        print(f"K-Mer: {feature_names[i]:<6} | Importance: {importances[i]*100:.2f}%")
        
    print("\nScript Finished successfully!")

if __name__ == "__main__":
    train_and_evaluate()
