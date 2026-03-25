import pandas as pd  # type: ignore
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # type: ignore
from sklearn.preprocessing import LabelEncoder  # type: ignore
from sklearn.model_selection import train_test_split  # type: ignore

def get_kmers(sequence, k=3):
    kmers = [sequence[x:x+k] for x in range(len(sequence) - k + 1)]
    return ' '.join(kmers)

def preprocess_dna_data(file_path='combined_dna_dataset.csv', k=3, test_size=0.2, random_state=42, use_tfidf=False):
    print(f"Loading dataset from '{file_path}'...")
    df = pd.read_csv(file_path)
    
    print(f"Converting sequences into {k}-mers...")
    df['kmers'] = df['sequence'].apply(lambda seq: get_kmers(seq, k=k))
    
    if use_tfidf:
        print("Vectorizing k-mers using TF-IDF...")
        vectorizer = TfidfVectorizer(lowercase=False)
    else:
        print("Vectorizing k-mers using CountVectorizer...")
        vectorizer = CountVectorizer(lowercase=False)
        
    X = vectorizer.fit_transform(df['kmers'])
    
    print("Encoding labels...")
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['label'])
    
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y 
    )
    
    print("\n--- Preprocessing Complete! ---")
    print(f"Classes Found: {list(label_encoder.classes_)}")
    print(f"Total vocabulary size (unique {k}-mers): {X.shape[1]}")
    
    # Return the 'vectorizer' object so other scripts can extract literal ML feature names later!
    return X_train, X_test, y_train, y_test, vectorizer

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, vectorizer = preprocess_dna_data()
