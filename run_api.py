"""Launch the FastAPI backend on port 8000.

Run:  python run_api.py
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("ui.api:app", host="127.0.0.1", port=8000, reload=False)
