# NexHeart: AI Cardiology Platform

A visually stunning, ultra-premium web application for visualizing Electrocardiogram (ECG) data and interacting with an AI cardiology assistant. Built by Innovation Academy Doctors.

## Features

* **Live Telemetry Interface:** A breathtaking glassmorphism dashboard featuring animated cosmic mesh backgrounds, neon gradient charting, and custom CSS micro-animations.
* **Instant ECG Visualization:** Upload CSV data containing ECG signals. The application parses the data utilizing `pandas` and renders a continuous, smoothed, interactive chart using Chart.js.
* **Automated Structural Analysis:** The backend instantly calculates signal characteristics (e.g., mean and standard deviation) to provide preliminary insights.
* **OpenAI Chat Integration:** Paste your OpenAI API key directly within the browser session to activate the "Cardio AI Assistant." The AI maintains the context of your uploaded ECG data, allowing you to ask specific questions about trends, anomalies, or general cardiology topics.
* **Zero-Dependency Frontend:** Built entirely with vanilla HTML, CSS (variables, grid/flexbox layouts), and JavaScript. No build step or heavy frontend framework required!

## Technology Stack

* **Backend:** Python, FastAPI, Uvicorn, Pandas, OpenAI Python SDK
* **Frontend:** Vanilla HTML5, modern CSS3 (Glassmorphism, CSS Variables, Animations), ES6 JavaScript
* **Charting:** Chart.js
* **Icons:** RemixIcon
* **Typography:** Plus Jakarta Sans (Google Fonts)

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/ecg_webapp.git
   cd ecg_webapp
   ```

2. **Create a Python Virtual Environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Requirements include: `fastapi`, `uvicorn`, `pandas`, `python-multipart`, `openai`)*

4. **Run the Application:**
   ```bash
   uvicorn main:app --port 8000 --reload
   ```

5. **Access the Web App:**
   Open your browser and navigate to: `http://127.0.0.1:8000/`

## Usage

1. **Upload Data:** Drag and drop a valid `.csv` file containing your ECG readings into the "Drag & Drop CSV" zone in the left sidebar. A sample dataset is included as `mock_ecg.csv`.
2. **Review Visualization:** The neon Chart.js graph will populate and animate based on the loaded data. Preliminary structural statistics will appear beneath the graph.
3. **Configure AI:** In the bottom left "API Config" panel, paste your OpenAI API key (starting with `sk-`). This key is stored *only* in the browser for the duration of your session.
4. **Chat with AI:** Use the Chat panel on the right side of the screen to ask the AI questions. It will remember the context of the CSV file you uploaded!

## Project Structure

```text
ecg_webapp/
├── main.py                  # FastAPI application entry point and endpoints
├── requirements.txt         # Python dependencies
├── mock_ecg.csv             # Sample dataset for testing
└── static/                  # Frontend directory
    ├── index.html           # Main dashboard layout
    ├── styles.css           # Ultra-premium glassmorphism and mesh animations
    └── app.js               # Frontend logic (Chart rendering, dragging, chat API)
```

## Credits

Developed for the Innovation Academy.
