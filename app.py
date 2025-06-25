from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

import vosk
import json
import wave
from groq import AsyncGroq
from pydub import AudioSegment
from functools import lru_cache
import langdetect

import zipfile
import requests
from pathlib import Path


def is_models_dir_empty():
    models_path = Path("models")
    return not models_path.exists() or not any(models_path.iterdir())


def download_file_from_google_drive(share_url: str, output_path: str):
    if "drive.google.com" in share_url:
        file_id = None
        if "id=" in share_url:
            file_id = share_url.split("id=")[-1].split("&")[0]
        elif "/d/" in share_url:
            file_id = share_url.split("/d/")[-1].split("/")[0]
        if not file_id:
            raise ValueError("Invalid Google Drive URL")
        direct_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    else:
        raise ValueError("Only Google Drive links supported.")

    with requests.get(direct_url, stream=True) as r:
        r.raise_for_status()
        with open(output_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)


def unzip_to_models(zip_path: str):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("models")


def setup_models(google_drive_url: str):
    if is_models_dir_empty():
        print("models/ is empty, downloading model zip...")
        zip_path = "model_download.zip"
        download_file_from_google_drive(google_drive_url, zip_path)
        print("Download complete. Extracting...")
        unzip_to_models(zip_path)
        os.remove(zip_path)
        print("Extraction complete.")
    else:
        print("models/ already populated. Skipping download.")


app = FastAPI()


models = {
    "ar": "vosk-model-small-ar-tn-0.1-linto",    # Arabic Tunisian small (closest)
    "ca": "vosk-model-small-ca-0.4",             # Catalan
    "cs": "vosk-model-small-cs-0.4-rhasspy",    # Czech
    "de": "vosk-model-small-de-0.15",            # German small
    "en": "vosk-model-small-en-us-0.15",         # English US small
    "es": "vosk-model-small-es-0.42",            # Spanish small
    "fa": "vosk-model-small-fa-0.42",            # Farsi small
    "fr": "vosk-model-small-fr-0.22",             # French small
    "gu": "vosk-model-small-gu-0.42",            # Gujarati small
    "hi": "vosk-model-small-hi-0.22",             # Hindi small
    "it": "vosk-model-small-it-0.22",              # Italian small
    "ja": "vosk-model-small-ja-0.22",              # Japanese small
    "ko": "vosk-model-small-ko-0.22",              # Korean small
    "nl": "vosk-model-small-nl-0.22",              # Dutch small
    "pl": "vosk-model-small-pl-0.22",              # Polish small
    "pt": "vosk-model-small-pt-0.3",               # Portuguese small
    "ru": "vosk-model-small-ru-0.22",              # Russian small
    "sv": "vosk-model-small-sv-rhasspy-0.15",      # Swedish small
    "te": "vosk-model-small-te-0.42",               # Telugu small
    "tg": "vosk-model-small-tg-0.22",               # Tajik small
    "tl": "vosk-model-tl-ph-generic-0.6",          # Tagalog (Filipino) - no small, but medium
    "tr": "vosk-model-small-tr-0.3",                # Turkish small
    "uk": "vosk-model-small-uk-v3-small",           # Ukrainian small
    "uz": "vosk-model-small-uz-0.22",               # Uzbek small
    "vi": "vosk-model-small-vn-0.4",                # Vietnamese small
    "eo": "vosk-model-small-eo-0.42",                # Esperanto small
}

api_key = os.getenv("GROQ_API_KEY")

client = AsyncGroq(api_key=api_key)

SECRET_HEADER_NAME = "X-RapidAPI-Proxy-Secret"
EXPECTED_SECRET = os.getenv("X_RAPIDAPI_PROXY_SECRET")


@app.middleware("http")
async def verify_rapidapi_secret(request: Request, call_next):
    secret = request.headers.get(SECRET_HEADER_NAME)

    if not secret or secret != EXPECTED_SECRET:
        return JSONResponse(status_code=401, content={"detail": "Unauthorized"})

    return await call_next(request)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.middleware("http")
async def add_exec_time_header(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    end_time = time.perf_counter()
    exec_time_ms = (end_time - start_time) * 1000

    response.headers["X-Exec-Time"] = f"{exec_time_ms:.2f}ms"
    return response


class URLRequest(BaseModel):
    url: str


def extract_video_id(url: str) -> str:
    import re
    patterns = [
        r'(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([^&\n?#]+)',
        r'youtube\.com\/watch\?.*v=([^&\n?#]+)'
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError("Invalid YouTube URL")


@lru_cache(maxsize=1000)
def get_transcript_api(video_id: str) -> str:
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        return ' '.join([entry['text'] for entry in transcript])
    except:
        return None


async def download_audio(url: str) -> str:
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': '%(id)s.%(ext)s',
        'extractaudio': True,
        'audioformat': 'wav',
        'audioquality': '192K',
    }
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = f"{info['id']}.{info['ext']}"
        title = info.get('title', '')
        description = info.get('description', '')
        
    audio = AudioSegment.from_file(filename)
    wav_filename = f"{info['id']}.wav"
    
    audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)
    audio.export(wav_filename, format="wav")
    
    if os.path.exists(filename):
        os.remove(filename)
    
    return wav_filename, title, description


def split_audio(filename: str, chunk_duration: int = 30) -> list:
    audio = AudioSegment.from_wav(filename)
    chunks = []
    chunk_length_ms = chunk_duration * 1000
    
    for i in range(0, len(audio), chunk_length_ms):
        chunk = audio[i:i + chunk_length_ms]
        chunk_filename = f"{filename}_chunk_{i//chunk_length_ms}.wav"
        
        chunk = chunk.set_channels(1).set_frame_rate(16000).set_sample_width(2)
        chunk.export(chunk_filename, format="wav")

        chunks.append(chunk_filename)
    
    return chunks


def transcribe_chunk_optimized(chunk_filename: str, lang: str) -> str:
    """Optimized transcription with larger buffer and better error handling"""
    model = vosk.Model(f"models/{models[lang]}")
    rec = vosk.KaldiRecognizer(model, 16000)
    rec.SetWords(True)
    
    try:
        wf = wave.open(chunk_filename, 'rb')
        text_parts = []
        
        buffer_size = 8000
        
        while True:
            data = wf.readframes(buffer_size)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                text_parts.append(result.get('text', ''))
        
        final_result = json.loads(rec.FinalResult())
        text_parts.append(final_result.get('text', ''))
        
        wf.close()
        return ' '.join(filter(None, text_parts))
        
    except Exception as e:
        print(f"Error transcribing {chunk_filename}: {e}")
        return ""
    finally:
        if os.path.exists(chunk_filename):
            os.remove(chunk_filename)


async def transcribe_with_vosk_optimized(audio_filename: str, lang: str = "en") -> str:
    """Optimized transcription with better parallelization"""
    chunks = split_audio(audio_filename, chunk_duration=60)
    
    max_workers = min(len(chunks), os.cpu_count() or 2)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        loop = asyncio.get_event_loop()
        tasks = [loop.run_in_executor(executor, transcribe_chunk_optimized, chunk, lang) for chunk in chunks]
        transcripts = await asyncio.gather(*tasks)
    
    if os.path.exists(audio_filename):
        os.remove(audio_filename)
    
    return ' '.join(filter(None, transcripts))


def chunk_text_by_size(text: str, chunk_size: int = 15000) -> list:
    """Simple text chunking by character count for large text processing"""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)
    
    return chunks


async def summarize(text: str, lang: str) -> str:
    """Summarize large texts using chunking and OpenAI-compatible Multiverse LLM"""
    try:
        chunks = chunk_text_by_size(text, chunk_size=8000)

        async def stream_summary(prompt: str, model: str = "llama-3.1-8b-instant") -> str:
            output = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt + f"\n Your answer should be in {lang} language"}],
                max_tokens=512,
                temperature=0.5,
                top_p=0.9,
                stream=False
            )
            return output.choices[0].message.content.strip()

        if len(chunks) == 1:
            return await stream_summary(
                prompt=f"Summarize concisely: {text}"
            )
        
        coros = [
            stream_summary(
                prompt=f"Summarize this part of a transcript (part {i+1} of {len(chunks)}): {chunk_text}"
            )
            for i, chunk_text in enumerate(chunks)
        ]

        chunk_summaries = await asyncio.gather(*coros)

        combined_text = "\n\n".join(chunk_summaries)

        return await stream_summary(
            prompt=f"Summarize concisely: {combined_text}"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multiverse (OpenAI-compatible) error: {str(e)}")


@app.post("/summarize")
async def summarize_video(request: URLRequest):
    output_language = "Ukrainian"
    try:
        start = time.perf_counter()
        video_id = extract_video_id(request.url)
        print(f"extract_video_id took {(time.perf_counter() - start) * 1000:.2f} ms")

        start = time.perf_counter()
        transcript = get_transcript_api(video_id)

        print(f"get_transcript_api took {(time.perf_counter() - start) * 1000:.2f} ms")

        if not transcript:
            start = time.perf_counter()
            audio_filename, title, description = await download_audio(request.url)
            print(f"download_audio_optimized took {(time.perf_counter() - start) * 1000:.2f} ms")

            start = time.perf_counter()

            lang = langdetect.detect(description)

            transcript = await transcribe_with_vosk_optimized(audio_filename, lang=lang)
            print(f"transcribe_with_vosk_optimized took {(time.perf_counter() - start) * 1000:.2f} ms")

        if not transcript:
            raise HTTPException(status_code=400, detail="Could not extract transcript")


        start = time.perf_counter()
        summary = await summarize(transcript, lang=output_language)
        print(f"summarize took {(time.perf_counter() - start) * 1000:.2f} ms")

        return {"data": summary}

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    
    GOOGLE_DRIVE_URL = "https://drive.google.com/file/d/1878Pti4E2en4mVhv39i_1ci5bhia1RVn/view?usp=sharing"
    setup_models(GOOGLE_DRIVE_URL)

    uvicorn.run(app, host="0.0.0.0", port=8000)
