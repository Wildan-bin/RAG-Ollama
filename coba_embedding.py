import ollama
 
kalimat = [
    "Kucing sedang tidur di sofa.",
    "Seekor anak kucing terlelap di kursi.",
    "Harga saham naik tajam hari ini.",
    "Hari ini harga saham naik tajam.",
]
 
hasil = ollama.embed(model="embeddinggemma", input=kalimat)
a, b, c, d = hasil["embeddings"]
 
 
def kemiripan(x, y):
    """Cosine similarity untuk vektor yang sudah dinormalisasi."""
    return sum(i * j for i, j in zip(x, y))
 
 
print(f"Panjang vektor: {len(a)}")
print(f"Kalimat 1 vs 2: {kemiripan(a, b):.2f}")
print(f"Kalimat 1 vs 3: {kemiripan(a, c):.2f}")
print(f"Kalimat 3 vs 4: {kemiripan(c, d):.2f}")