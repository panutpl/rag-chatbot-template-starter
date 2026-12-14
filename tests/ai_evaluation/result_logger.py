import csv 
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_FILE = PROJECT_ROOT/ "test_results"/ "rag_evaluation_results.csv"


def save_results_to_csv(result):
    
    with open(CSV_FILE, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=result.keys())

        # Write headers if the file is empty
        if file.tell() == 0:
            writer.writeheader()

        writer.writerow(result)