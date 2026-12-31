# RAG-Ollama

Sistem tanya-jawab dokumen menggunakan **Retrieval-Augmented Generation (RAG)** dengan [Ollama](https://ollama.com/) untuk embedding, [ChromaDB](https://www.trychroma.com/) sebagai database vektor, dan model chat berbasis **API** (OpenAI-compatible) dari [InferHub](https://api.inferhub.dev).

Dokumen di folder `dokumen/` dipecah menjadi chunk, diubah menjadi vektor dengan Ollama, dan disimpan di database vektor ChromaDB. Saat ada pertanyaan, sistem mencari chunk yang paling mirip lalu menjadikannya konteks untuk model chat API yang menjawab secara streaming.

## Alur Kerja (RAG)

1. **Indexing** — `indeks.py` membaca dokumen, memotongnya menjadi chunk (~800 karakter), lalu menyimpan vektornya ke `chroma_db/`.
2. **Retrieval** — `tanya.py` mengubah pertanyaan menjadi vektor dan mencari chunk paling mirip.
3. **Augmentation** — chunk hasil pencarian disisipkan ke dalam prompt sebagai konteks.
4. **Generation** — model chat API (`deepseek-v4-flash`, dapat diganti lewat variabel lingkungan `MODEL_CHAT`) menjawab berdasarkan konteks secara streaming.

## Struktur File

- `indeks.py` — membuat/memperbarui indeks vektor dari dokumen di folder `dokumen/` (mendukung `.txt`, `.md`, `.pdf`)
- `tanya.py` — CLI tanya-jawab interaktif berdasarkan dokumen
- `coba_embedding.py` — mencoba model embedding dan mengukur kemiripan kalimat
- `dokumen/` — folder berisi dokumen sumber yang akan di-index
- `chroma_db/` — database vektor (dibuat otomatis oleh `indeks.py`)

## Persiapan

1. Install [Ollama](https://ollama.com/) lalu tarik model embedding:

    ```sh
    ollama pull embeddinggemma
    ```

2. Buat virtual environment dan install dependensi Python:

    ```sh
    python -m venv .venv
    .venv\Scripts\activate   # Windows
    pip install -r requirements.txt
    ```

3. Siapkan API key untuk model chat — buat file `.env` di folder proyek:

    ```env
    INFERHUB_API_KEY=isi_dengan_api_key_anda
    MODEL_CHAT=deepseek-v4-flash
    ```

    > `MODEL_CHAT` bersifat opsional; jika tidak diisi, default-nya `deepseek-v4-flash`.

## Cara Pakai

1. Letakkan dokumen (`.txt`, `.md`, `.pdf`) di folder `dokumen/`.

2. Index dokumen:

    ```sh
    python indeks.py
    ```

3. Tanya jawab AI:

    ```sh
    python tanya.py
    ```

Ketik `keluar` atau `exit` untuk menghentikan sesi tanya-jawab.

## Fitur

- Jawaban hanya berdasarkan konteks yang relevan dari dokumen
- Model chat berbasis API (OpenAI-compatible) yang dapat diganti lewat variabel lingkungan `MODEL_CHAT`
- Animasi spinner loading saat menunggu jawaban dari model chat
- Jawaban streaming — teks langsung tampil begitu token pertama datang, tidak perlu menunggu seluruh respons selesai
- Sumber setiap jawaban ditampilkan setelah respons
- Dukungan dokumen PDF selain teks biasa
- Ukuran dan jumlah chunk yang dapat disesuaikan di bagian atas `indeks.py` dan `tanya.py`