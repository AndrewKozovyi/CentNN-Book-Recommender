import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ==========================================
# ЧАСТИНА 1: Алгоритм CentNN
# ==========================================
def update_cnn_weight(x, w, N_counts, winner_idx, loser_idx, epoch):
    w[winner_idx] = w[winner_idx] + (1.0 / (N_counts[winner_idx] + 1)) * (x - w[winner_idx])
    N_counts[winner_idx] += 1

    if epoch != 0 and loser_idx is not None:
        if N_counts[loser_idx] > 1:
            w[loser_idx] = w[loser_idx] - (1.0 / (N_counts[loser_idx] - 1)) * (x - w[loser_idx])
        N_counts[loser_idx] = max(0, N_counts[loser_idx] - 1)

    return w, N_counts


def centnn(X, M, max_epochs=50):
    N_data = X.shape[0]
    c = np.mean(X, axis=0)

    epsilon = 1e-4
    w = np.zeros((M, X.shape[1]))
    w[0] = c + epsilon
    w[1] = c - epsilon

    N_counts = np.zeros(M)
    N_counts[0] = N_data
    N_counts[1] = 0

    k = 2
    history_winners = np.zeros(N_data, dtype=int)

    print(f"Починаємо класичну кластеризацію CentNN (Даних: {N_data}, Кластерів: {M})")

    while k <= M:
        epoch = 0

        while True:
            loser = 0

            if epoch == 0:
                N_counts[:k] = 0
                N_counts[0] = N_data

            for n in range(N_data):
                x_n = X[n]

                distances = np.sum((w[:k] - x_n) ** 2, axis=1)
                j = np.argmin(distances)

                i = None
                if epoch != 0:
                    i = history_winners[n]

                if epoch == 0 or i != j:
                    w, N_counts = update_cnn_weight(x_n, w, N_counts, j, i, epoch)
                    loser += 1

                history_winners[n] = j

            epoch += 1

            if loser == 0 or epoch >= max_epochs:
                break

        print(f"  Пройдено для k={k} кластерів за епох: {epoch}.")

        if k < M:
            errors = np.zeros(k)
            for idx in range(k):
                cluster_indices = np.where(history_winners == idx)[0]
                if len(cluster_indices) > 0:
                    cluster_data = X[cluster_indices]
                    diff = cluster_data - w[idx]
                    errors[idx] = np.sum(diff * diff)

            split_idx = np.argmax(errors)

            w[k] = w[split_idx] - epsilon
            w[split_idx] = w[split_idx] + epsilon

            N_counts[k] = 0
            k += 1
        else:
            break

    print("Кластеризацію завершено!")
    return w, history_winners


# ==========================================
# ЧАСТИНА 2: Обробка даних книг
# ==========================================
def load_robust_csv(filepath):
    df = pd.read_csv(filepath, low_memory=False, on_bad_lines='skip', encoding='latin-1')
    if len(df.columns) < 3:
        df = pd.read_csv(filepath, low_memory=False, on_bad_lines='skip', sep=';', encoding='latin-1')
    return df


def load_and_preprocess_books():
    books = load_robust_csv('Books.csv')
    users = load_robust_csv('Users.csv')
    ratings = load_robust_csv('Ratings.csv')

    if books is None or users is None or ratings is None:
        return None

    books.columns = books.columns.str.strip().str.lower().str.replace('"', '')
    users.columns = users.columns.str.strip().str.lower().str.replace('"', '')
    ratings.columns = ratings.columns.str.strip().str.lower().str.replace('"', '')

    books.rename(columns={'book-title': 'title', 'book_title': 'title',
                          'book-author': 'author', 'book_author': 'author',
                          'year-of-publication': 'year', 'year_of_publication': 'year'}, inplace=True)

    users.rename(columns={'user-id': 'user_id', 'user_id': 'user_id'}, inplace=True)

    ratings.rename(columns={'user-id': 'user_id', 'user_id': 'user_id',
                            'book-rating': 'rating', 'book_rating': 'rating'}, inplace=True)

    books = books[['isbn', 'title', 'author', 'year', 'publisher']]

    existing_user_cols = [col for col in ['user_id', 'location', 'age'] if col in users.columns]
    if 'user_id' not in existing_user_cols:
        print("Критична помилка: У Users.csv немає стовпця 'user_id'!")
        return None
    users = users[existing_user_cols]

    ratings = ratings[['user_id', 'isbn', 'rating']]

    data = ratings.merge(books, on='isbn')
    return data


def filter_and_create_pivot(data, min_user_ratings, min_book_ratings):
    user_counts = data['user_id'].value_counts()
    active_users = user_counts[user_counts >= min_user_ratings].index
    filtered_data = data[data['user_id'].isin(active_users)]

    book_counts = filtered_data['title'].value_counts()
    popular_books = book_counts[book_counts >= min_book_ratings].index
    final_data = filtered_data[filtered_data['title'].isin(popular_books)]

    pivot_table = final_data.pivot_table(index='title', columns='user_id', values='rating').fillna(0)
    return pivot_table


# ==========================================
# ЧАСТИНА 3: Рекомендації (KNN та CentNN)
# ==========================================
def get_knn_recommendations(book_title, pivot_table, model, n_recommendations=10):
    book_idx = pivot_table.index.get_loc(book_title)
    distances, indices = model.kneighbors(pivot_table.iloc[book_idx, :].values.reshape(1, -1),
                                          n_neighbors=n_recommendations + 1)

    recommendations = []
    for i in range(1, len(distances.flatten())):
        recommendations.append(pivot_table.index[indices.flatten()[i]])
    return recommendations


def get_centnn_recommendations(book_title, pivot_table, M=10, n_recommendations=10):
    book_idx = pivot_table.index.get_loc(book_title)

    X = pivot_table.values
    w, labels = centnn(X, M=M, max_epochs=20)

    target_cluster = labels[book_idx]
    cluster_indices = np.where(labels == target_cluster)[0]
    cluster_indices = cluster_indices[cluster_indices != book_idx]

    if len(cluster_indices) == 0:
        print("Ця книга виявилась унікальною. Пошук найближчому сусідньому кластері...")

        distances_to_centroids = np.sum((w - X[book_idx]) ** 2, axis=1)
        distances_to_centroids[target_cluster] = np.inf

        second_best_cluster = np.argmin(distances_to_centroids)

        cluster_indices = np.where(labels == second_best_cluster)[0]
        cluster_indices = cluster_indices[cluster_indices != book_idx]

    recommendations = []
    for idx in cluster_indices[:n_recommendations]:
        recommendations.append(pivot_table.index[idx])

    return recommendations


def single_recommendation_request(pivot_table, model_knn, section_title):
    print(f"\n{'=' * 40}")
    print(f" {section_title}")
    print(f"{'=' * 40}")
    print("Ось кілька прикладів книг, які є в базі:")
    for b in pivot_table.index[:5]:
        print(f"  - {b}")

    book_title = input("\nВведіть точну назву книги (або 'q' для відміни): ")

    if book_title.lower() == 'q':
        return

    if book_title not in pivot_table.index:
        print(f"Помилка: Книгу '{book_title}' не знайдено.")
        print("\n")
        return

    print(f"\nШукаємо рекомендації для: '{book_title}'...")

    knn_recs = get_knn_recommendations(book_title, pivot_table, model_knn, n_recommendations=10)
    print("\nKNN Рекомендації:")
    for i, r in enumerate(knn_recs, 1):
        print(f"  {i}. {r}")

    centnn_recs = get_centnn_recommendations(book_title, pivot_table, M=15, n_recommendations=10)
    print("\nCentNN Рекомендації:")
    for i, r in enumerate(centnn_recs, 1):
        print(f"  {i}. {r}")

    print("\n")


def plot_clusters(data, labels, centroids, title):
    plt.figure(figsize=(10, 7))
    plt.scatter(data[:, 0], data[:, 1], c=labels, s=10, cmap='rainbow', alpha=0.5)
    plt.scatter(centroids[:, 0], centroids[:, 1], c='black', marker='X', s=200, label='Centroids')
    plt.title(title)
    plt.legend()
    plt.show()

# ==========================================
# ГОЛОВНИЙ БЛОК ВИКОНАННЯ
# ==========================================
if __name__ == "__main__":
    data = load_and_preprocess_books()

    pivot_base = None
    model_knn_base = None
    pivot_less = None
    model_knn_less = None

    if data is not None:
        print("Створення зведеної таблиці (Користувачі >= 200, Книги >= 50)...")
        pivot_base = filter_and_create_pivot(data, 200, 50)
        print(f"Розмір базової таблиці: {pivot_base.shape}")

        if pivot_base.shape[0] > 0:
            model_knn_base = NearestNeighbors(metric='euclidean', algorithm='brute')
            model_knn_base.fit(pivot_base.values)

        print("Створення зведеної таблиці зі ЗМЕНШЕНИМИ обмеженнями (Користувачі >= 50, Книги >= 25)...")
        pivot_less = filter_and_create_pivot(data, 50, 25)
        print(f"Розмір розширеної таблиці: {pivot_less.shape}")

        if pivot_less.shape[0] > 0:
            model_knn_less = NearestNeighbors(metric='euclidean', algorithm='brute')
            model_knn_less.fit(pivot_less.values)

    while True:
        print("1. Запустити кластеризацію CentNN (s1, a2, D31)")
        print("2. Рекомендації книг (Базові обмеження 200/50)")
        print("3. Рекомендації книг (Зменшені обмеження 50/25)")
        print("4. Вихід")

        choice = input("\nОберіть пункт меню (1-4): ")

        if choice == '1':
            files_to_process = {"s1.txt": 15, "a2.txt": 35, "D31.txt": 31}
            for filename, M in files_to_process.items():
                print(f"\nЗавантаження {filename} та початок тренування...")
                cluster_data = np.loadtxt(filename)
                w, labels = centnn(cluster_data, M=M)
                plot_clusters(cluster_data, labels, w[:M], f"Кластеризація CentNN для {filename}")
            print("\n")

        elif choice == '2':
            if pivot_base is not None and pivot_base.shape[0] > 0:
                single_recommendation_request(pivot_base, model_knn_base, "РЕКОМЕНДАЦІЇ (Базові обмеження 200/50)")

        elif choice == '3':
            if pivot_less is not None and pivot_less.shape[0] > 0:
                single_recommendation_request(pivot_less, model_knn_less, "РЕКОМЕНДАЦІЇ (Зменшені обмеження 50/25)")

        elif choice == '4':
            break

        else:
            print("Неправильний вибір. Будь ласка, введіть число від 1 до 4.\n")