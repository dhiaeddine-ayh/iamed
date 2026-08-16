import csv
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

def read_csv(file_path):
    x_coords = []
    y_coords = []
    with open(file_path, 'r') as csvfile:
        csv_reader = csv.reader(csvfile)
        next(csv_reader)  # Skip header
        for row in csv_reader:
            x_coords.append(float(row[0]))
            y_coords.append(float(row[1]))
    return x_coords, y_coords

def plot_ecg(x_coords, y_coords, output_path):
    plt.figure(figsize=(12, 6))
    plt.plot(x_coords, y_coords, color='blue', linewidth=1)
    plt.title('ECG Diagram')
    plt.xlabel('X-coordinate')
    plt.ylabel('Y-coordinate')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.gca().invert_yaxis()  # Invert y-axis to match typical ECG orientation
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ECG diagram saved as {output_path}")

def select_file():
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    return file_path

def main():
    print("Please select the CSV file containing ECG coordinates.")
    csv_path = select_file()
    
    if not csv_path:
        print("No file selected. Exiting.")
        return
    
    print(f"Processing {csv_path}...")
    x_coords, y_coords = read_csv(csv_path)
    
    output_path = csv_path.rsplit('.', 1)[0] + '_diagram.png'
    plot_ecg(x_coords, y_coords, output_path)
    print("Conversion complete!")

if __name__ == "__main__":
    main()