from sentence_transformers import SentenceTransformer
m = SentenceTransformer("sberbank-ai/sbert_large_nlu_ru")
v = m.encode(["источник воды", "родник"])
print(v.shape)  # ожидается (2, 1024)