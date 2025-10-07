import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import unicodedata

# ==========================
# 1. Exemple de données
# ==========================
data = [
    {"id": 1, "title": "Concert Baroque", "description": "Concert autour de Bach et Vivaldi", "category": "Musique"},
    {"id": 2, "title": "Expo Photo Urbaine", "description": "Photographies de la vie urbaine", "category": "Exposition"},
    {"id": 3, "title": "Théâtre contemporain", "description": "Pièce moderne sur la mémoire et la ville", "category": "Théâtre"},
    {"id": 4, "title": "Concert Jazz", "description": "Trio Jazz moderne et improvisation", "category": "Musique"},
    {"id": 5, "title": "Atelier Dessin", "description": "Initiation au dessin d’observation", "category": "Atelier"},
]
df = pd.DataFrame(data)

# ==========================
# 2. Préparer le texte
# ==========================
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    # Normaliser les accents
    text = unicodedata.normalize('NFKD', text)
    text = text.encode('ascii', 'ignore').decode('utf-8')  # remove accents
    return text

df["text"] = (df["title"] + " " + df["description"]).apply(clean_text)

# ==========================
# 3. TF-IDF + similarité cosinus
# ==========================
vectorizer = TfidfVectorizer(stop_words="english")  # utiliser 'english' ou 'french' si stopwords disponibles
tfidf = vectorizer.fit_transform(df["text"])
similarity = cosine_similarity(tfidf, tfidf)

# ==========================
# 4. Recommandation simple
# ==========================
def recommend_event(event_id, top_k=3):
    index = df.index[df["id"] == event_id][0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    print(f"\nÉvénement de référence : {df.loc[index, 'title']}")
    print("Recommandations :")
    for i, score in scores[1:top_k+1]:
        print(f"- {df.loc[i, 'title']} (score {score:.2f})")

# ==========================
# 5. Test rapide
# ==========================
if __name__ == "__main__":
    recommend_event(1)
