import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer


# Fixed dataset
data = {
    'movie_id': [1, 2, 3, 4, 5, 6],
    'title': ['Superman', 'Avengers: the end game', 'Like crazy', 'Titanic', 'The Notebook', 'Brigerton'],
    'genre': ['action', 'action', 'emotional drama', 'romance drama', 'romance drama', 'romance drama']
}

df = pd.DataFrame(data)

# Converting the genres into numerical vectors
c = CountVectorizer()
genre_matrix = c.fit_transform(df['genre'])

# similarity
similarity = cosine_similarity(genre_matrix)

# recommender
def recommend(movie_title):
    if movie_title not in df['title'].values:
        return "Movie is not found!"
    idx = df[df['title'] == movie_title].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    recommended = [df.iloc[i[0]]['title'] for i in scores[1:4]]
    return recommended

# Testing with movies that exist in dataset
print("Recommendations for Titanic:")
print(recommend("Titanic"))

print("Recommendations for Superman:")
print(recommend("Superman"))