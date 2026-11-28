import time
from fastapi import FastAPI
from pydantic import BaseModel
from ai_engine import RAGEngine

app = FastAPI(title="API Asisten Dokumen Internal v2")
engine = RAGEngine(folder_dokumen="docs")

class RequestPertanyaan(BaseModel):
    teks: str

@app.post("/tanya")
def endpoint_tanya(data: RequestPertanyaan):
    waktu_mulai = time.perf_counter()
    hasil = engine.cari_jawaban(data.teks)
    durasi_ms = (time.perf_counter() - waktu_mulai) * 1000
    
    return {
        "pertanyaan_user": data.teks,
        "respon_ai": hasil,
        "response_time_ms": round(durasi_ms, 3)
    }

@app.post("/reload")
def endpoint_reload():
    engine.muat_dokumen()
    return {
        "status": "berhasil",
        "total_potongan_teks": len(engine.potongan_teks),
        "pesan": "Dokumen dari folder docs berhasil dimuat ulang dan cache dibersihkan."
    }