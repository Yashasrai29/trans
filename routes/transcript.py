from fastapi import APIRouter, UploadFile, File
from fastapi.responses import FileResponse
import whisper
import edge_tts
import asyncio
import tempfile
import pyttsx3
import os
import time

# Manually set FFmpeg path
ffmpeg_path = r"C:\Users\dell\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin"
os.environ["PATH"] += os.pathsep + ffmpeg_path


trans_router = APIRouter()
model = whisper.load_model("tiny")

@trans_router.post("/transcribe/")
async def transcribe_audio(file: UploadFile = File()):
    # Save file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as temp_file:
        temp_file.write(await file.read())
        temp_file_path = temp_file.name

    # Transcribe
    try:
        result = model.transcribe(temp_file_path)
        return {"transcription": result["text"]}
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            

@trans_router.post("/text-to-speech/")
async def text_to_speech(text: str):
    audio_path = os.path.join(os.getcwd(), "output.mp3")  # Use explicit path

    engine = pyttsx3.init()
    engine.save_to_file(text, audio_path)
    engine.runAndWait()
    time.sleep(2)  # Ensure file is fully written

    if not os.path.exists(audio_path):
        raise HTTPException(status_code=500, detail="TTS generation failed.")

    return FileResponse(audio_path, media_type="audio/mpeg", filename="output.mp3")

@trans_router.post("/text-to-speech-voice-selection/")
async def text_to_speech(text: str, gender: str = "FEMALE"):
    audio_path = os.path.join(os.getcwd(), "output.mp3")  # Use explicit path

    engine = pyttsx3.init()
    
    # Get available voices
    voices = engine.getProperty("voices")

    # Select voice based on gender
    if gender == "MALE":
        engine.setProperty("voice", voices[0].id)  # Male voice (adjust index if needed)
    else:
        engine.setProperty("voice", voices[1].id)  # Female voice (adjust index if needed)
    
    engine.save_to_file(text, audio_path)
    engine.runAndWait()
    time.sleep(2)  # Ensure file is fully written

    if not os.path.exists(audio_path):
        raise HTTPException(status_code=500, detail="TTS generation failed.")

    return FileResponse(audio_path, media_type="audio/mpeg", filename="output.mp3")
 
        
@trans_router.post("/text-to-speech-2/")
async def text_to_speech(text: str):
    try:
        # Create a temporary file
        temp_audio_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        audio_path = temp_audio_file.name
        temp_audio_file.close()  # Close file so edge_tts can write to it

        # Generate TTS audio
        tts = edge_tts.Communicate(text, voice="en-US-JennyNeural")
        await tts.save(audio_path)

        # Ensure file exists
        if not os.path.exists(audio_path):
            raise HTTPException(status_code=500, detail="TTS generation failed.")

        # Return file response
        return FileResponse(audio_path, media_type="audio/mpeg", filename="output.mp3")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) 