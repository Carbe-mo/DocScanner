from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import cv2
import numpy as np
import io
from scanner_logic import ScannerService

app = FastAPI(title="Smart Doc Scanner API")

# Mount static and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/scan")
async def scan_document(
    file: UploadFile = File(...),
    mode: str = Form("bw"),
    quality: int = Form(90)
):
    # Read the file bytes
    contents = await file.read()
    
    # Efficiently decode bytes to OpenCV image
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        return {"error": "Invalid image format"}

    # Process the image
    processed_img, detected = ScannerService.scan_image(image, mode=mode)
    
    # Efficiently encode back to JPEG
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, buffer = cv2.imencode('.jpg', processed_img, encode_param)
    
    # Return as a streaming response
    return StreamingResponse(
        io.BytesIO(buffer), 
        media_type="image/jpeg",
        headers={"X-Document-Detected": str(detected)}
    )

if __name__ == "__main__":
    import uvicorn
    import os
    # Use the PORT environment variable if it exists (for Render), 
    # otherwise default to 8000 (for local)
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
