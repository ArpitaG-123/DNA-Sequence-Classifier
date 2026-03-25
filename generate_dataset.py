import csv
import os
import re

# Parameters
CHUNK_SIZE = 100
MIN_LENGTH = 50
OUTPUT_FILE = 'combined_dna_dataset.csv'

# Mapping file names to their corresponding label
FILE_LABEL_MAP = {
    'human.txt': 'Human',
    'dog.txt': 'Dog',
    'chimpanzee.txt': 'Chimpanzee'
}

def clean_sequence(seq: str) -> str:
    """Removes any characters that are not A, T, G, or C."""
    # Convert to uppercase
    seq = seq.upper()
    # Keep only A, T, G, C using regular expressions
    return re.sub(r'[^ATGC]', '', seq)

def process_file(file_name: str, label: str):
    """
    Reads a text file, cleans the text into a single DNA sequence,
    and returns a list of sequence chunks of size CHUNK_SIZE.
    Ignores chunks shorter than MIN_LENGTH.
    """
    chunks_with_labels = []
    
    # Check if file exists before processing
    if not os.path.exists(file_name):
        print(f"Warning: '{file_name}' not found. Skipping...")
        return chunks_with_labels
        
    print(f"Processing '{file_name}'...")
    
    # Read the entire file
    with open(file_name, 'r', encoding='utf-8') as f:
        data = f.read()
        
    # Clean the sequence
    cleaned_seq = clean_sequence(data)
    
    # Split into chunks of CHUNK_SIZE
    for i in range(0, len(cleaned_seq), CHUNK_SIZE):
        chunk = cleaned_seq[i:i + CHUNK_SIZE]  # type: ignore
        
        # Keep chunk only if it meets minimum length requirement
        if len(chunk) >= MIN_LENGTH:
            chunks_with_labels.append({'sequence': chunk, 'label': label})
            
    print(f"Extracted {len(chunks_with_labels)} valid chunks from '{file_name}'.")
    return chunks_with_labels

def main():
    print("Starting DNA dataset generation...")
    all_data = []
    
    # Process each file and collect data
    for file_name, label in FILE_LABEL_MAP.items():
        data_chunks = process_file(file_name, label)
        all_data.extend(data_chunks)
        
    # Save to CSV
    if not all_data:
        print(f"\nNo valid sequences found. '{OUTPUT_FILE}' will not be created.")
        return
        
    print(f"\nSaving {len(all_data)} total sequences to '{OUTPUT_FILE}'...")
    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['sequence', 'label']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in all_data:
            writer.writerow(row)
            
    print(f"Dataset generation complete! File saved as: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
