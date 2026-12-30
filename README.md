# RAG-Ollama

Sistem tanya-jawab dokumen menggunakan **Retrieval-Augmented Generation (RAG)** dengan [Ollama](https://ollama.com/) dan [ChromaDB](https://www.trychroma.com/).

Dokumen di folder `dokumen/` dipecah menjadi chunk, diubah menjadi vektor, dan disimpan di database vektor ChromaDB. Saat ada pertanyaan, sistem mencari chunk yang paling mirip lalu menjadikannya konteks untuk model chat.

## Alur Kerja (RAG)

1. **Indexing** — `indeks.py` membaca dokumen, memotongnya menjadi chunk (~800 karakter), lalu menyimpan vektornya ke `chroma_db/`.
2. **Retrieval** — `tanya.py` mengubah pertanyaan menjadi vektor dan mencari chunk paling mirip.
3. **Augmentation** — chunk hasil pencarian disisipkan ke dalam prompt sebagai konteks.
4. **Generation** — model chat (`llama3.2`) menjawab berdasarkan konteks secara streaming.

## Struktur File

- `indeks.py` — membuat/memperbarui indeks vektor dari dokumen di folder `dokumen/` (mendukung `.txt`, `.md`, `.pdf`)
- `tanya.py` — CLI tanya-jawab interaktif berdasarkan dokumen
- `coba_embedding.py` — mencoba model embedding dan mengukur kemiripan kalimat
- `dokumen/` — folder berisi dokumen sumber yang akan di-index
- `chroma_db/` — database vektor (dibuat otomatis oleh `indeks.py`)

## Persiapan

1. Install [Ollama](https://ollama.com/) lalu tarik model yang dibutuhkan:

    ```sh
    ollama pull embeddinggemma
    ollama pull llama3.2
    ```

2. Buat virtual environment dan install dependensi Python:

    ```sh
    python -m venv .venv
    .venv\Scripts\activate   # Windows
    pip install -r requirements.txt
    ```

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
- Sumber setiap jawaban ditampilkan setelah respons
- Dukungan dokumen PDF selain teks biasa
- Ukuran dan jumlah chunk yang dapat disesuaikan di bagian atas `indeks.py` dan `tanya.py`