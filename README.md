# RAG-Ollama

Sistem tanya-jawab dokumen menggunakan **Retrieval-Augmented Generation (RAG)** dengan [Ollama](https://ollama.com/) dan [ChromaDB](https://www.trychroma.com/).

## Struktur File
- `indeks.py` — membuat/memperbarui indeks vektor dari dokumen di folder `dokumen/`
- `tanya.py` — CLI tanya-jawab interaktif berdasarkan dokumen
- `coba_embedding.py` — mencoba model embedding

## Persiapan
1. Install [Ollama](https://ollama.com/) lalu jalankan:
   ````sh
   ollama pull embeddinggemma
   ollama pull llama3.2

2. Install dependensi python
    ````sh
    pip install -r requirements.txt

## Cara Pakai
1. Index dokumen:
    ````sh
    python indeks.py

2. Tanya jawab AI:
    ````sh
    python tanya.py