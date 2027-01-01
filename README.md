# RAG-Ollama

Sistem tanya-jawab dokumen menggunakan **Retrieval-Augmented Generation (RAG)** dengan [Ollama](https://ollama.com/) untuk embedding dan [ChromaDB](https://www.trychroma.com/) sebagai database vektor. Untuk model chat, ada **2 pilihan**: model **API** (OpenAI-compatible, default) atau model **lokal** `llama3.2`.

Dokumen di folder `dokumen/` dipecah menjadi chunk, diubah menjadi vektor dengan Ollama, dan disimpan di database vektor ChromaDB. Saat ada pertanyaan, sistem mencari chunk yang paling mirip lalu menjadikannya konteks untuk model chat yang menjawab secara streaming.

## Alur Kerja (RAG)

1. **Indexing** — `indeks.py` membaca dokumen, memotongnya menjadi chunk (~800 karakter), lalu menyimpan vektornya ke `chroma_db/`.
2. **Retrieval** — `tanya.py` mengubah pertanyaan menjadi vektor dan mencari chunk paling mirip.
3. **Augmentation** — chunk hasil pencarian disisipkan ke dalam prompt sebagai konteks.
4. **Generation** — model chat menjawab berdasarkan konteks secara streaming, baik via API (`deepseek-v4-flash`) maupun lokal (`llama3.2`).

## Struktur File

- `indeks.py` — membuat/memperbarui indeks vektor dari dokumen di folder `dokumen/` (mendukung `.txt`, `.md`, `.pdf`)
- `tanya.py` — CLI tanya-jawab interaktif berdasarkan dokumen
- `coba_embedding.py` — mencoba model embedding dan mengukur kemiripan kalimat
- `dokumen/` — folder berisi dokumen sumber yang akan di-index
- `chroma_db/` — database vektor (dibuat otomatis oleh `indeks.py`)

## Persiapan Umum (kedua skenario)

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

3. Letakkan dokumen (`.txt`, `.md`, `.pdf`) di folder `dokumen/`, lalu index:

    ```sh
    python indeks.py
    ```

---

## Skenario 1: Model Chat API (default)

Model chat dipanggil melalui API OpenAI-compatible dari [InferHub](https://api.inferhub.dev). Cocok jika tidak ingin membebani komputer lokal.

### Konfigurasi

Buat file `.env` di folder proyek:

```env
INFERHUB_API_KEY=isi_dengan_api_key_anda
MODEL_CHAT=deepseek-v4-flash
```

> `MODEL_CHAT` opsional; jika tidak diisi, default-nya `deepseek-v4-flash`.

### Cara Pakai

```sh
python tanya.py
```

Fitur yang berjalan: animasi spinner saat menunggu jawaban dan streaming respons langsung dari API.

---

## Skenario 2: Model Chat Lokal llama3.2

Model chat dijalankan langsung di mesin Anda via Ollama — tanpa perlu API key.

### Konfigurasi

1. Tarik model chat lokal:

    ```sh
    ollama pull llama3.2
    ```

2. Ubah bagian *Generation* di `tanya.py`: ganti pemanggilan API dengan `ollama.chat`, dan set `MODEL_CHAT` ke model lokal:

    ```python
    MODEL_CHAT = "llama3.2"  # ganti nilai MODEL_CHAT di bagian atas tanya.py

    # Ganti blok stream client_chat.chat.completions... dengan:
    for bagian in ollama.chat(model=MODEL_CHAT, messages=pesan, stream=True):
        print(bagian["message"]["content"], end="", flush=True)
    ```

    > Dengan model lokal, klien OpenAI (`client_chat`) dan file `.env` tidak diperlukan lagi.

### Cara Pakai

```sh
python tanya.py
```

---

## Fitur

- Jawaban hanya berdasarkan konteks yang relevan dari dokumen
- Pencarian bisa dibatasi ke satu dokumen dengan menyebut `@namafile`; nama boleh disingkat tanpa simbol/ekstensi (mis. `@panduankaryawan`, `@Panduan Karyawan`, atau `@kebijakan`)
- Dukungan 2 model chat: API (OpenAI-compatible, bisa diganti lewat `MODEL_CHAT`) atau lokal `llama3.2`
- Animasi spinner loading saat menunggu jawaban dari model chat
- Jawaban streaming — teks langsung tampil begitu token pertama datang, tidak perlu menunggu seluruh respons selesai
- Sumber setiap jawaban ditampilkan setelah respons
- Dukungan dokumen PDF selain teks biasa
- Ukuran dan jumlah chunk yang dapat disesuaikan di bagian atas `indeks.py` dan `tanya.py`