import os
import glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class RAGEngine:
    def __init__(self, folder_dokumen: str = "docs"):
        self.folder_dokumen = folder_dokumen
        self.potongan_teks = []
        self.sumber_file = []
        self.cache = {}
        self.vectorizer = TfidfVectorizer()
        self.matriks_dokumen = None
        
        self.muat_dokumen()

    def muat_dokumen(self):
        self.potongan_teks.clear()
        self.sumber_file.clear()
        self.cache.clear()
        
        jalur_file = glob.glob(os.path.join(self.folder_dokumen, "*.txt"))
        
        for file_path in jalur_file:
            nama_file = os.path.basename(file_path)
            with open(file_path, "r", encoding="utf-8") as f:
                for baris in f:
                    teks_bersih = baris.strip()
                    if teks_bersih:
                        self.potongan_teks.append(teks_bersih)
                        self.sumber_file.append(nama_file)
                        
        if self.potongan_teks:
            self.matriks_dokumen = self.vectorizer.fit_transform(self.potongan_teks)

    def cari_jawaban(self, pertanyaan: str) -> dict:
        kunci_cache = pertanyaan.strip().lower()
        
        if kunci_cache in self.cache:
            hasil_cache = self.cache[kunci_cache].copy()
            hasil_cache["from_cache"] = True
            return hasil_cache

        if not self.potongan_teks or self.matriks_dokumen is None:
            return {
                "status": "kosong",
                "jawaban": "Belum ada dokumen yang dimuat di folder docs.",
                "sumber": None,
                "confidence_score": 0.0,
                "from_cache": False
            }

        vektor_pertanyaan = self.vectorizer.transform([pertanyaan])
        skor_kemiripan = cosine_similarity(vektor_pertanyaan, self.matriks_dokumen).flatten()
        
        indeks_terbaik = skor_kemiripan.argmax()
        skor_tertinggi = float(skor_kemiripan[indeks_terbaik])

        if skor_tertinggi < 0.15:
            hasil = {
                "status": "tidak_ditemukan",
                "jawaban": "Maaf, informasi tersebut tidak ditemukan dalam dokumen.",
                "sumber": None,
                "confidence_score": round(skor_tertinggi, 3),
                "from_cache": False
            }
        else:
            hasil = {
                "status": "sukses",
                "jawaban": self.potongan_teks[indeks_terbaik],
                "sumber": self.sumber_file[indeks_terbaik],
                "confidence_score": round(skor_tertinggi, 3),
                "from_cache": False
            }

        self.cache[kunci_cache] = hasil
        return hasil