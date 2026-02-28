import os
import io
import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel

app = FastAPI(title="ECG Visualizer & AI Chat")

# --- Dummy AI Setup ---
# In a real application, you would initialize openai.AsyncOpenAI() here
# and use it in the /api/chat endpoint.
# ----------------------

class ChatMessage(BaseModel):
    message: str
    context: str | None = None
    api_key: str | None = None

# Ensure static directory exists
os.makedirs("static", exist_ok=True)

# Mount the static files directory to serve the frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_index():
    from fastapi.responses import FileResponse
    return FileResponse("static/index.html")

@app.post("/api/upload-ecg")
async def upload_ecg(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed.")
    
    try:
        content = await file.read()
        df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        
        # Assuming the CSV has a column for time and a column for the ECG value.
        # If headers are different, we try to guess or just use the first two columns.
        if len(df.columns) >= 2:
            time_col = df.columns[0]
            val_col = df.columns[1]
        elif len(df.columns) == 1:
            # If only one column, generate a time index
            val_col = df.columns[0]
            df['time'] = range(len(df))
            time_col = 'time'
        else:
            raise ValueError("CSV is empty or invalid format.")

        # Limit data size for frontend performance (e.g., first 1000 points)
        df_subset = df.head(1000)
        
        labels = df_subset[time_col].tolist()
        values = df_subset[val_col].tolist()
        
        # Default analysis/description based on basic stats
        mean_val = df[val_col].mean()
        std_val = df[val_col].std()
        
        description = f"Successfully loaded {len(df)} data points from {file.filename}. "
        description += f"The signal has a mean value of {mean_val:.2f} and standard deviation of {std_val:.2f}. "
        description += "This is a basic structural overview. Please ask the AI for more detailed analysis."

        return JSONResponse(content={
            "labels": labels,
            "values": values,
            "description": description,
            "filename": file.filename
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat")
async def chat_with_ai(chat_req: ChatMessage):
    if not chat_req.api_key or not chat_req.api_key.startswith("sk-"):
        return JSONResponse(content={
            "response": "Please provide a valid OpenAI API key in the sidebar to enable live AI analysis. Right now, I am operating in simulated mode."
        })

    import openai
    
    try:
        # Initialize the OpenAI client with the provided key
        client = openai.AsyncOpenAI(api_key=chat_req.api_key)
        
        system_prompt = "You are an expert Cardiology AI Assistant. Analyze the user's ECG data and answer their questions professionally and concisely."
        if chat_req.context:
            system_prompt += f"\nHere is the context of the user's uploaded ECG signal: {chat_req.context}"

        completion = await client.chat.completions.create(
            model="gpt-3.5-turbo", # using 3.5-turbo as a reliable default, can be upgraded to 4o
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": chat_req.message}
            ],
            max_tokens=250,
            temperature=0.7
        )
        
        ai_response = completion.choices[0].message.content
        return JSONResponse(content={"response": ai_response})
        
    except openai.AuthenticationError:
        return JSONResponse(status_code=401, content={"response": "Authentication failed. The provided OpenAI API key is instantly rejected or invalid."})
    except Exception as e:
        return JSONResponse(status_code=500, content={"response": f"An error occurred while connecting to OpenAI: {str(e)}"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
