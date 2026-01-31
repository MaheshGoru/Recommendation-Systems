import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import MiniBatchKMeans
from sentence_transformers import SentenceTransformer

import zipfile, requests, io, os, warnings

# ================= CONFIG =================
warnings.filterwarnings("ignore")
RANDOM_STATE = 42
TOP_K = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# ================= DATA =================
def load_ml1m():
    url = "http://files.grouplens.org/datasets/movielens/ml-1m.zip" # Changed from ml-100k.zip to ml-1m.zip
    if not os.path.exists("ml-1m"):
        r = requests.get(url)
        zipfile.ZipFile(io.BytesIO(r.content)).extractall()

    movies = pd.read_csv(
    "ml-1m/movies.dat", sep="::",
    names=["movieId","title","genres"],
    engine="python",
    encoding="latin-1")

    ratings = pd.read_csv(
    "ml-1m/ratings.dat", sep="::",
    names=["userId","movieId","rating","timestamp"],
    engine="python",
    encoding="latin-1")

    u_map = {u:i for i,u in enumerate(ratings.userId.unique())}
    i_map = {i:j for j,i in enumerate(ratings.movieId.unique())}

    ratings["u_idx"] = ratings.userId.map(u_map)
    ratings["i_idx"] = ratings.movieId.map(i_map)

    movies["i_idx"] = movies.movieId.map(i_map)
    movies.dropna(inplace=True)
    movies["i_idx"] = movies["i_idx"].astype(int)

    return ratings, movies, len(u_map), len(i_map)

ratings, movies, n_users, n_items = load_ml1m()

# ================= SPLITS =================
def temporal_80_20(df):
    df = df.sort_values(["u_idx","timestamp"])
    df["pct"] = df.groupby("u_idx")["timestamp"].rank(pct=True)
    return df[df.pct<=0.8], df[df.pct>0.8]

def temporal_loo(df):
    df = df.sort_values(["u_idx","timestamp"])
    test = df.groupby("u_idx").tail(1)
    train = df.drop(test.index)
    return train, test

train_80, test_80 = temporal_80_20(ratings)
train_loo, test_loo = temporal_loo(ratings)

# ================= METRICS =================
def metrics_80(scores, gt, k=10):
    P, H, N = [], [], []
    for u, rel in gt.items():
        if u not in scores: continue
        top = np.argsort(scores[u])[-k:][::-1]
        hit = len(set(top)&rel)
        P.append(hit/k)
        H.append(hit>0)
        dcg = sum(1/np.log2(i+2) for i,x in enumerate(top) if x in rel)
        idcg = sum(1/np.log2(i+2) for i in range(min(k,len(rel))))
        N.append(dcg/idcg if idcg>0 else 0)
    return np.mean(P), np.mean(H), np.mean(N)

def metrics_loo(predict, pairs, seen, items, k=10):
    H, N = [], []
    for u,i in pairs:
        cand = list(items - seen.get(u,set()) - {i})
        neg = np.random.choice(cand, min(99,len(cand)), replace=False)
        eval_i = np.append([i], neg)
        scores = predict(u, eval_i)
        rank = np.argsort(scores)[::-1]
        top = eval_i[rank[:k]]
        hit = i in top
        H.append(hit)
        if hit:
            pos = np.where(eval_i[rank]==i)[0][0]
            N.append(1/np.log2(pos+2))
        else:
            N.append(0)
    return np.mean(H), np.mean(N)

# ================= MODELS =================

# ---- Content Based ----
class ContentBased:
    def __init__(self, use_pop=False):
        self.use_pop = use_pop

    def fit(self, df, movies):
        model = SentenceTransformer("all-MiniLM-L6-v2")
        movies = movies.sort_values("i_idx")

        g = movies.genres.str.replace("|"," ")
        self.item_emb = 0.8*model.encode(g.tolist()) + \
                        0.2*model.encode(movies.title.tolist())

        self.user_emb = np.zeros((n_users, self.item_emb.shape[1]))
        for u,g in df.groupby("u_idx"):
            w = g.rating.values.reshape(-1,1)
            self.user_emb[u] = (self.item_emb[g.i_idx.values]*w).sum(0)/(w.sum()+1e-9)

        if self.use_pop:
            p = df.groupby("i_idx").size()
            self.pop = np.zeros(n_items)
            self.pop[p.index] = np.log1p(p.values)
            self.pop /= self.pop.max()

    def predict(self,u,idxs=None):
        if idxs is None: idxs=np.arange(n_items)
        s = cosine_similarity(self.user_emb[u][None], self.item_emb[idxs]).ravel()
        if self.use_pop: s *= (1+0.5*self.pop[idxs])
        return s

# ---- User KNN ----
class UserKNN:
    def fit(self,df):
        self.mat = csr_matrix((df.rating,(df.u_idx,df.i_idx)),shape=(n_users,n_items))
        self.sim = cosine_similarity(self.mat,dense_output=False)
    def predict(self,u,idxs=None):
        if idxs is None: idxs=np.arange(n_items)
        sim = self.sim[u].toarray().ravel()
        nb = np.argsort(sim)[-11:-1]
        return (self.mat[nb][:,idxs].toarray()*sim[nb][:,None]).sum(0)/(sim[nb].sum()+1e-9)

# ---- Item KNN (FIXED) ----
class ItemKNN:
    def fit(self, df):
        self.mat = csr_matrix(
            (df.rating, (df.i_idx, df.u_idx)),
            shape=(n_items, n_users)
        )
        self.sim = cosine_similarity(self.mat, dense_output=False)

    def predict(self, u, idxs=None):
        if idxs is None:
            idxs = np.arange(n_items)

        user_ratings = self.mat[:, u].toarray().ravel()
        rated_items = np.where(user_ratings > 0)[0]

        if len(rated_items) == 0:
            return np.zeros(len(idxs))

        scores = self.sim[idxs][:, rated_items].dot(user_ratings[rated_items])
        return scores.ravel()

# ---- User Clustering (FIXED) ----
class UserCluster:
    def fit(self,df):
        mat = csr_matrix((df.rating,(df.u_idx,df.i_idx)),shape=(n_users,n_items))
        svd = TruncatedSVD(50,random_state=RANDOM_STATE)
        X = svd.fit_transform(mat)
        km = MiniBatchKMeans(20,random_state=RANDOM_STATE)
        self.labels = km.fit_predict(X)
        self.centroids = km.cluster_centers_@svd.components_
    def predict(self,u,idxs=None):
        if idxs is None: idxs=np.arange(n_items)
        return self.centroids[self.labels[u]][idxs]

# ---- SVD (FIXED) ----
class SVDModel:
    def fit(self, df):
        mat = csr_matrix(
            (df.rating.astype(np.float32), (df.u_idx, df.i_idx)),
            shape=(n_users, n_items)
        )

        sums = mat.sum(axis=1).A.ravel()
        cnts = np.diff(mat.indptr)
        self.mean = sums / np.maximum(cnts, 1)

        mat.data -= self.mean[mat.nonzero()[0]]

        self.svd = TruncatedSVD(n_components=20, random_state=RANDOM_STATE)
        self.U = self.svd.fit_transform(mat)
        self.V = self.svd.components_

    def predict(self, u, idxs=None):
        if idxs is None:
            idxs = np.arange(n_items)
        return self.U[u] @ self.V[:, idxs] + self.mean[u]

# ---- Hybrid ----
class HybridWrapper:
    def fit(self,df,movies):
        self.svd=SVDModel(); self.cb=ContentBased()
        self.svd.fit(df); self.cb.fit(df,movies)
    def predict(self,u,idxs=None):
        s1=self.svd.predict(u,idxs); s2=self.cb.predict(u,idxs)
        n=lambda x:(x-x.min())/(x.max()-x.min()+1e-9)
        return 0.6*n(s1)+0.4*n(s2)

# ---- BPR (FIXED) ----
class BPRWrapper:
    def predict(self, u, idxs=None):
        if idxs is None:
            idxs = np.arange(n_items)

        U, I = self.model
        u_t = torch.tensor([u], device=DEVICE)
        i_t = torch.tensor(idxs, device=DEVICE)

        with torch.no_grad():
            scores = (U(u_t) * I(i_t)).sum(dim=1)

        return scores.cpu().numpy()

# ---- NeuMF (FIXED) ----
class NeuMFWrapper:
    def fit(self,df):
        self.m = nn.Sequential(
            nn.Embedding(n_users,32),nn.Embedding(n_items,32),
            nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1)
        ).to(DEVICE)
        opt=optim.Adam(self.m.parameters(),lr=0.005)
        loss_fn=nn.BCEWithLogitsLoss()
        u=df.u_idx.values; i=df.i_idx.values
        for _ in range(2):
            neg=np.random.randint(0,n_items,len(u))
            X=torch.cat([torch.tensor(u),torch.tensor(u)]).to(DEVICE)
            Y=torch.cat([torch.tensor(i),torch.tensor(neg)]).to(DEVICE)
            lab=torch.cat([torch.ones(len(u)),torch.zeros(len(u))]).to(DEVICE)
            out=self.m[2](torch.cat([self.m[0](X),self.m[1](Y)],1)).squeeze()
            loss=loss_fn(out,lab); opt.zero_grad(); loss.backward(); opt.step()
    def predict(self,u,idxs=None):
        if idxs is None: idxs=np.arange(n_items)
        with torch.no_grad():
            return self.m[2](torch.cat([
                self.m[0](torch.tensor([u]*len(idxs),device=DEVICE)),
                self.m[1](torch.tensor(idxs,device=DEVICE))
            ],1)).cpu().numpy().ravel()

# ================= EXECUTION =================

algorithms = [
    ("Content-Based", lambda: ContentBased(use_pop=False)),
    ("Content-Based + Popularity", lambda: ContentBased(use_pop=True)),
    ("User-KNN", UserKNN),
    ("Item-KNN", ItemKNN),
    ("User-Cluster CF", UserCluster),
    ("Matrix Factorization (SVD)", SVDModel),
    ("Hybrid (SVD + Content)", HybridWrapper)]

results = []
all_items = set(range(n_items))

# --- Prepare evaluation data ---
test_80_gt = test_80.groupby("u_idx")["i_idx"].apply(set).to_dict()
eval_users_80 = np.random.choice(
    list(test_80_gt.keys()),
    min(200, len(test_80_gt)),
    replace=False
)

test_loo_pairs = test_loo[["u_idx","i_idx"]].values
eval_pairs_loo = test_loo_pairs[
    np.random.choice(len(test_loo_pairs), min(200, len(test_loo_pairs)), replace=False)
]

train_80_seen = train_80.groupby("u_idx")["i_idx"].apply(set).to_dict()
train_loo_seen = train_loo.groupby("u_idx")["i_idx"].apply(set).to_dict()

# --- Run benchmark ---
for name, cls in algorithms:
    print(f"\n[{name}]")

    # -------- 80/20 --------
    model_80 = cls()
    if "movies" in model_80.fit.__code__.co_varnames:
        model_80.fit(train_80, movies)
    else:
        model_80.fit(train_80)

    scores_80 = {}
    for u in eval_users_80:
        s = model_80.predict(u)
        seen = train_80_seen.get(u, set())
        if seen:
            s[list(seen)] = -np.inf
        scores_80[u] = s

    p80, h80, n80 = metrics_80(scores_80, test_80_gt)

    # -------- LOO --------
    model_loo = cls()
    if "movies" in model_loo.fit.__code__.co_varnames:
        model_loo.fit(train_loo, movies)
    else:
        model_loo.fit(train_loo)

    hloo, nloo = metrics_loo(
        model_loo.predict,
        eval_pairs_loo,
        train_loo_seen,
        all_items
    )

    results.append([
        name, p80, h80, n80, hloo, nloo
    ])

# ================= RESULTS =================

df = pd.DataFrame(
    results,
    columns=[
        "Algorithm",
        "Precision@10 (80/20)",
        "HitRate@10 (80/20)",
        "NDCG@10 (80/20)",
        "HitRate@10 (LOO)",
        "NDCG@10 (LOO)"
    ]
)

# Format nicely
for c in df.columns[1:]:
    if "NDCG" in c:
        df[c] = df[c].map(lambda x: f"{x:.3f}")
    else:
        df[c] = df[c].map(lambda x: f"{x:.2%}")

print("\n" + "=" * 95)
print("FINAL RESULTS – MOVIELENS 1M (TEMPORAL REAL-WORLD EVALUATION)")
print("=" * 95)
print(df.to_string(index=False))
print("=" * 95)
