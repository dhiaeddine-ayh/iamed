import cv2
import numpy as np
import csv
import os
import tkinter as tk
from tkinter import filedialog

def ecg_to_csv(image_path):
    # Read the image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Apply threshold to isolate the ECG line
    _, binary = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Assume the longest contour is the ECG line
    ecg_contour = max(contours, key=cv2.contourArea)
    
    # Extract x and y coordinates
    coordinates = []
    for point in ecg_contour:
        x, y = point[0]
        coordinates.append([x, y])
    
    # Sort coordinates by x value
    coordinates.sort(key=lambda x: x[0])
    
    return coordinates

def select_file():
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.gif")])
    return file_path

def save_csv(coordinates, original_file_path):
    # Generate output CSV path
    directory = os.path.dirname(original_file_path)
    filename = os.path.splitext(os.path.basename(original_file_path))[0]
    output_csv_path = os.path.join(directory, f"{filename}_ecg.csv")
    
    # Write coordinates to CSV
    with open(output_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x', 'y'])  # Header
        writer.writerows(coordinates)
    
    print(f"CSV file created at {output_csv_path}")

def main():
    print("Please select an ECG image file.")
    image_path = select_file()
    
    if not image_path:
        print("No file selected. Exiting.")
        return
    
    print(f"Processing {image_path}...")
    coordinates = ecg_to_csv(image_path)
    save_csv(coordinates, image_path)
    print("Conversion complete!")

if __name__ == "__main__":
    main()