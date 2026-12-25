from sentence_transformers import CrossEncoder

model = CrossEncoder("BAAI/bge-reranker-base")  # loaded once

def rerank(question, chunks, k=8):
    # 1. make (question, chunk text) pairs
    pairs = [(question, chunk.page_content) for chunk in chunks]

    # 2. one score per pair
    scores = model.predict(pairs)

    # 3. sort by score, highest first
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)

    # 4. keep only the chunks, top k
    return [chunk for score, chunk in ranked[:k]]