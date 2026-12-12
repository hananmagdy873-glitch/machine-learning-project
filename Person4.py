"""
Person 4: K-Means, GMM, Bisecting K-Means + GUI

Input:
    X: Prepared features from Person 3 (after Scaling/PCA)
    y: Optional activity labels (used ONLY for evaluation, never as a feature)

Algorithms:
    1. K-Means
    2. Gaussian Mixture Model (GMM)
    3. Bisecting K-Means

Evaluation:
    Silhouette (on a sample), Davies-Bouldin, Calinski-Harabasz
    ARI, NMI, Purity (when an activity label column is chosen)

GUI:
    Dataset loading, algorithm selection, clustering (background thread),
    evaluation table, visualization (PCA 2D), best-k scan, CSV export
"""

import os
import threading

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.cluster import KMeans, BisectingKMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

# ==========================================================
# PART A: CORE LOGIC (no GUI code, easy to test)
# ==========================================================

SEED = 42

METRIC_COLUMNS = ("Algorithm", "Clusters", "Silhouette", "Davies-Bouldin",
                  "Calinski-Harabasz", "ARI", "NMI", "Purity")
METRIC_KEYS = ("n_clusters", "silhouette", "davies_bouldin",
               "calinski_harabasz", "ARI", "NMI", "purity")


# ---------- algorithms ----------

def run_kmeans(X, k, seed=SEED):
    model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    return model.labels_, model


def run_gmm(X, k, covariance_type="full", seed=SEED):
    model = GaussianMixture(n_components=k, covariance_type=covariance_type,
                            n_init=3, random_state=seed).fit(X)
    return model.predict(X), model


def run_bisecting(X, k, strategy="biggest_inertia", seed=SEED):
    model = BisectingKMeans(n_clusters=k, bisecting_strategy=strategy,
                            random_state=seed, n_init=10).fit(X)
    return model.labels_, model


ALGOS = {
    "K-Means": run_kmeans,
    "GMM": run_gmm,
    "Bisecting K-Means": run_bisecting,
}


# ---------- metrics ----------

def purity(y_true, y_pred):
    table = pd.crosstab(y_pred, y_true)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(X, labels, y=None, sample=10000, seed=SEED):
    res = {"n_clusters": len(np.unique(labels))}
    found = res["n_clusters"]

    if 1 < found < len(X):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), min(sample, len(X)), replace=False)
        sampled = labels[idx]
        # Silhouette needs >= 2 clusters inside the sample
        if 1 < len(np.unique(sampled)) < len(idx):
            res["silhouette"] = silhouette_score(X[idx], sampled)
        else:
            res["silhouette"] = np.nan
        res["davies_bouldin"] = davies_bouldin_score(X, labels)
        res["calinski_harabasz"] = calinski_harabasz_score(X, labels)
    else:
        res["silhouette"] = res["davies_bouldin"] = res["calinski_harabasz"] = np.nan

    if y is not None:
        res["ARI"] = adjusted_rand_score(y, labels)
        res["NMI"] = normalized_mutual_info_score(y, labels)
        res["purity"] = purity(np.asarray(y), labels)
    return res


# ---------- data preparation ----------

def prepare_data(df, columns, label_col=None):
    """Return X, y, valid_mask. Rows with a missing label are dropped from X and y together."""
    if not columns:
        raise ValueError("Please select the prepared features.")
    if label_col and label_col in columns:
        raise ValueError("Activity label cannot be used as a feature.")

    feats = df[columns].replace([np.inf, -np.inf], np.nan)
    if feats.isna().any().any():
        raise ValueError("Selected features contain missing values. "
                         "Use the prepared dataset from Person 3.")
    X = feats.to_numpy(dtype=float)

    valid = np.ones(len(df), dtype=bool)
    y = None
    if label_col:
        s = df[label_col]
        valid = s.notna().to_numpy()
        X = X[valid]
        y = s[valid].to_numpy()

    if len(X) < 3:
        raise ValueError("Not enough samples.")
    return X, y, valid


# ---------- run / scan ----------

def cluster_all(X, y, k, algo_names, use_pca):
    """Run the chosen algorithms. Returns (results, 2D plot coordinates)."""
    results = {}
    for name in algo_names:
        labels, model = ALGOS[name](X, k)
        results[name] = {
            "labels": labels,
            "scores": evaluate(X, labels, y),
            "sizes": pd.Series(labels).value_counts().sort_index(),
        }
    if use_pca and X.shape[1] > 2:
        Z = PCA(2, random_state=SEED).fit_transform(X)
    elif X.shape[1] >= 2:
        Z = X[:, :2]
    else:
        Z = np.column_stack([X[:, 0], np.zeros(len(X))])
    return results, Z


def scan_k(X, ks=range(2, 16), y=None, algo_names=None):
    algo_names = algo_names or list(ALGOS)
    rows = []
    for k in ks:
        for name in algo_names:
            labels, model = ALGOS[name](X, k)
            r = {"algo": name, "k": k, **evaluate(X, labels, y)}
            if hasattr(model, "inertia_"):
                r["inertia"] = model.inertia_
            if name == "GMM":
                r["bic"], r["aic"] = model.bic(X), model.aic(X)
            rows.append(r)
    return pd.DataFrame(rows)


def metrics_dataframe(results):
    """One row per algorithm, fixed columns (missing ones become NaN)."""
    table = pd.DataFrame({n: r["scores"] for n, r in results.items()}).T
    return table.reindex(columns=list(METRIC_KEYS))


# ==========================================================
# PART B: GUI
# ==========================================================
# GUI_START

df = None
dataset_name = ""
last_run = {}       # snapshot of the LAST run (columns, label, valid mask, results) -> used by export
scan_df = None
metrics_table = None

root = tk.Tk()
root.title("Person 4 - PAMAP2 Clustering")
root.geometry("1350x900")
root.configure(bg="#f0f2f5")

algorithm_var = tk.StringVar(value="All Algorithms")
label_var = tk.StringVar(value="None")
k_var = tk.IntVar(value=5)
min_k_var = tk.IntVar(value=2)
max_k_var = tk.IntVar(value=10)
pca_var = tk.BooleanVar(value=True)


def chosen_algorithms():
    sel = algorithm_var.get()
    return list(ALGOS) if sel == "All Algorithms" else [sel]


def read_int(var, name):
    try:
        return int(var.get())
    except (tk.TclError, ValueError):
        raise ValueError(f"'{name}' must be a whole number.")


def set_busy(busy, text=""):
    state = tk.DISABLED if busy else tk.NORMAL
    run_button.config(state=state, text="Running..." if busy else "Run Clustering")
    scan_button.config(state=state, text="Scanning..." if busy else "Scan K Values")
    status_label.config(text=text)


def write_details(text):
    details_text.delete("1.0", tk.END)
    details_text.insert(tk.END, text)


# ---------- load ----------

def refresh_feature_list(*_):
    """Numeric columns except the label column; keeps the current selection."""
    if df is None:
        return
    keep = {columns_list.get(i) for i in columns_list.curselection()}
    lab = label_var.get()
    # subject_id is metadata, not a sensor/activity feature.
    cols = [
        c for c in df.select_dtypes(include=np.number).columns
        if c not in (lab, "subject_id")
    ]
    columns_list.delete(0, tk.END)
    for i, c in enumerate(cols):
        columns_list.insert(tk.END, c)
        if c in keep:
            columns_list.select_set(i)


def load_dataset():
    global df, dataset_name, last_run, scan_df, metrics_table
    file_path = filedialog.askopenfilename(
        title="Select Person 3 Features (PCA recommended)", filetypes=[("CSV Files", "*.csv")])
    if not file_path:
        return
    try:
        data = pd.read_csv(file_path)
        if data.empty:
            raise ValueError("Dataset is empty.")

        # Person 3 saves features and labels in separate files.
        # If the selected file is X_windows_pca.csv (recommended) or
        # X_windows_scaled.csv, automatically attach labels_windows.csv
        # from the same folder. The files are aligned by row order.
        base_name = os.path.basename(file_path).lower()
        if base_name in ("x_windows_pca.csv", "x_windows_scaled.csv"):
            labels_path = os.path.join(os.path.dirname(file_path), "labels_windows.csv")
            if not os.path.isfile(labels_path):
                raise FileNotFoundError(
                    "labels_windows.csv was not found beside the selected features file."
                )
            labels = pd.read_csv(labels_path)
            if len(labels) != len(data):
                raise ValueError(
                    f"Rows do not match: features={len(data)}, labels={len(labels)}. "
                    "Use outputs generated together by Person 3."
                )
            # Keep activity_id for evaluation and subject_id as metadata only.
            for col in ("activity_id", "subject_id"):
                if col in labels.columns:
                    data[col] = labels[col].to_numpy()

        if data.select_dtypes(include=np.number).empty:
            raise ValueError("No numeric features found in the dataset.")

        df = data
        dataset_name = os.path.basename(file_path)
        last_run, scan_df, metrics_table = {}, None, None
        display_metrics()

        # Activity labels are evaluation targets, never clustering features.
        label_choices = ["None"] + (
            ["activity_id"] if "activity_id" in df.columns else
            [c for c in df.columns if c not in ("subject_id",)]
        )
        label_menu["values"] = label_choices
        label_var.set("activity_id" if "activity_id" in df.columns else "None")
        columns_list.delete(0, tk.END)
        refresh_feature_list()

        dataset_info.config(text=f"Dataset: {dataset_name}\nRows: {len(df)}\n"
                                 f"Columns: {len(df.columns)}")
        write_details("Dataset loaded.\n1) Choose the activity label (optional, evaluation only).\n"
                      "2) Select the prepared features.\n3) Run Clustering or Scan K Values.")
    except Exception as e:
        messagebox.showerror("Loading Error", str(e))


def select_all_features():
    columns_list.select_set(0, tk.END)


def prepare_input():
    if df is None:
        raise ValueError("Please load a dataset first.")
    idx = columns_list.curselection()
    columns = [columns_list.get(i) for i in idx]
    lab = label_var.get()
    label_col = None if lab == "None" else lab
    X, y, valid = prepare_data(df, columns, label_col)
    return X, y, columns, label_col, valid


# ---------- run clustering (background thread) ----------

def run_clustering():
    try:
        X, y, columns, label_col, valid = prepare_input()
        k = read_int(k_var, "Number of Clusters")
        if k < 2 or k >= len(X):
            raise ValueError("K must be between 2 and number of samples - 1.")
    except Exception as e:
        messagebox.showerror("Input Error", str(e))
        return

    algos, use_pca = chosen_algorithms(), pca_var.get()
    set_busy(True, "Clustering... please wait")

    def worker():
        try:
            results, Z = cluster_all(X, y, k, algos, use_pca)
            root.after(0, lambda: on_run_done(results, Z, y, columns,
                                              label_col, valid, k, use_pca))
        except Exception as e:
            msg = str(e)
            root.after(0, lambda: on_error(msg))

    threading.Thread(target=worker, daemon=True).start()


def on_error(msg):
    set_busy(False)
    messagebox.showerror("Execution Error", msg)


def on_run_done(results, Z, y, columns, label_col, valid, k, use_pca):
    global last_run, metrics_table
    last_run = {"results": results, "columns": columns,
                "label": label_col, "valid": valid}
    metrics_table = metrics_dataframe(results)
    set_busy(False, "Done.")
    display_metrics()

    # plots
    figure.clear()
    panels = len(results) + (1 if y is not None else 0)
    pca_used = use_pca and len(columns) > 2
    xl = "PC1" if pca_used else columns[0]
    yl = "PC2" if pca_used else (columns[1] if len(columns) > 1 else "")
    for i, (name, r) in enumerate(results.items()):
        ax = figure.add_subplot(1, panels, i + 1)
        ax.scatter(Z[:, 0], Z[:, 1], c=r["labels"], cmap="viridis", s=8, alpha=0.7)
        ax.set_title(name); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=0.2)
    if y is not None:
        ax = figure.add_subplot(1, panels, panels)
        ax.scatter(Z[:, 0], Z[:, 1], c=pd.factorize(y)[0], cmap="tab20", s=8, alpha=0.7)
        ax.set_title("True activities"); ax.set_xlabel(xl); ax.grid(alpha=0.2)
    figure.tight_layout()
    canvas.draw()
    notebook.select(0)

    lines = [f"Samples: {len(Z)} | Features: {len(columns)} | K = {k} | "
             f"Silhouette on a sample of {min(10000, len(Z))} rows"]
    for name, r in results.items():
        lines.append(f"{name} cluster sizes -> " +
                     ", ".join(f"{c}:{n}" for c, n in r["sizes"].items()))
    write_details("\n".join(lines))


def display_metrics():
    for item in metrics_tree.get_children():
        metrics_tree.delete(item)
    if metrics_table is None:
        return
    for name, row in metrics_table.iterrows():
        values = []
        for key in METRIC_KEYS:
            v = row[key]
            if pd.isna(v):
                values.append("N/A")
            elif key == "n_clusters":
                values.append(str(int(v)))
            else:
                values.append(f"{v:.4f}")
        metrics_tree.insert("", tk.END, values=(name, *values))


# ---------- scan k (background thread) ----------

def run_scan():
    try:
        X, y, columns, label_col, valid = prepare_input()
        a, b = read_int(min_k_var, "Min K"), read_int(max_k_var, "Max K")
        if a < 2 or b <= a:
            raise ValueError("Invalid K range.")
        if b >= len(X):
            raise ValueError("Maximum K must be smaller than sample count.")
    except Exception as e:
        messagebox.showerror("Input Error", str(e))
        return

    algos = chosen_algorithms()
    set_busy(True, f"Scanning K = {a}..{b} ({len(algos)} algorithm(s))... please wait")

    def worker():
        try:
            res = scan_k(X, range(a, b + 1), y, algos)
            root.after(0, lambda: on_scan_done(res))
        except Exception as e:
            msg = str(e)
            root.after(0, lambda: on_error(msg))

    threading.Thread(target=worker, daemon=True).start()


def on_scan_done(res):
    global scan_df
    scan_df = res
    set_busy(False, "Scan done.")

    scan_figure.clear()
    axs = scan_figure.subplots(2, 2)
    for name, g in res.groupby("algo", sort=False):
        axs[0, 0].plot(g["k"], g["silhouette"], marker="o", label=name)
        axs[0, 1].plot(g["k"], g["davies_bouldin"], marker="o", label=name)
        if "inertia" in g and g["inertia"].notna().any():
            axs[1, 0].plot(g["k"], g["inertia"], marker="o", label=name)
    axs[0, 0].set_title("Silhouette (higher = better)"); axs[0, 0].legend(fontsize=8)
    axs[0, 1].set_title("Davies-Bouldin (lower = better)")
    axs[1, 0].set_title("Elbow (inertia)")
    if axs[1, 0].lines:
        axs[1, 0].legend(fontsize=8)
    g = res[res["algo"] == "GMM"]
    if not g.empty:
        axs[1, 1].plot(g["k"], g["bic"], marker="o", color="tab:red")
    axs[1, 1].set_title("GMM BIC (lower = better)")
    for ax in axs.ravel():
        ax.set_xlabel("K"); ax.grid(alpha=0.2)
    scan_figure.tight_layout()
    scan_canvas.draw()
    notebook.select(1)

    best = res.loc[res.groupby("algo")["silhouette"].idxmax()]
    lines = ["Best K by Silhouette:"]
    for _, r in best.iterrows():
        lines.append(f"  {r['algo']:<20} K = {int(r['k'])}   silhouette = {r['silhouette']:.4f}")
    lines.append("Confirm with Elbow / BIC / Davies-Bouldin, not Silhouette alone.")
    write_details("\n".join(lines))


# ---------- export ----------

def export_results():
    if not last_run:
        messagebox.showwarning("Warning", "Run clustering first.")
        return
    file_path = filedialog.asksaveasfilename(
        defaultextension=".csv", filetypes=[("CSV Files", "*.csv")],
        initialfile="clustering_results.csv")
    if not file_path:
        return
    try:
        base = os.path.splitext(file_path)[0]

        # rows/labels come from the LAST RUN, not from the current GUI selection
        out = df.loc[last_run["valid"]].copy()
        for name, r in last_run["results"].items():
            out[name + "_Cluster"] = r["labels"]
        out.to_csv(file_path, index=False)

        if metrics_table is not None:
            metrics_table.to_csv(base + "_metrics.csv")
        if scan_df is not None:
            scan_df.to_csv(base + "_scan_k.csv", index=False)
        messagebox.showinfo("Success", "Results exported successfully!")
    except Exception as e:
        messagebox.showerror("Export Error", str(e))


# ==========================================================
# GUI LAYOUT
# ==========================================================

tk.Label(root, text="PAMAP2 Clustering Algorithms", font=("Arial", 22, "bold"),
         bg="#f0f2f5", fg="#243b53").pack(pady=10)

main_frame = tk.Frame(root, bg="#f0f2f5")
main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

# ----- left panel -----
left_frame = tk.Frame(main_frame, bg="white", width=310, padx=12, pady=10)
left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=8)
left_frame.pack_propagate(False)

tk.Label(left_frame, text="Project Controls", font=("Arial", 16, "bold"),
         bg="white").pack(pady=6)
dataset_info = tk.Label(left_frame, text="Dataset: Not Loaded", bg="white",
                        wraplength=270, justify=tk.LEFT)
dataset_info.pack(pady=4)
tk.Button(left_frame, text="Load Person 3 Features CSV", command=load_dataset,
          bg="#3498db", fg="white", width=27).pack(pady=6)

tk.Label(left_frame, text="Activity Label (Optional)", font=("Arial", 10, "bold"),
         bg="white").pack(pady=3)
label_menu = ttk.Combobox(left_frame, textvariable=label_var, values=["None"],
                          state="readonly", width=27)
label_menu.pack()
label_menu.bind("<<ComboboxSelected>>", refresh_feature_list)

tk.Label(left_frame, text="Select Prepared Features", font=("Arial", 11, "bold"),
         bg="white").pack(pady=4)
feature_frame = tk.Frame(left_frame, bg="white")
feature_frame.pack(fill=tk.X)
feature_scroll = tk.Scrollbar(feature_frame)
feature_scroll.pack(side=tk.RIGHT, fill=tk.Y)
columns_list = tk.Listbox(feature_frame, selectmode=tk.MULTIPLE, height=7, width=30,
                          exportselection=False, yscrollcommand=feature_scroll.set)
columns_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
feature_scroll.config(command=columns_list.yview)
tk.Button(left_frame, text="Select All", command=select_all_features,
          width=12).pack(pady=3)

tk.Label(left_frame, text="Select Algorithm", font=("Arial", 10, "bold"),
         bg="white").pack(pady=3)
ttk.Combobox(left_frame, textvariable=algorithm_var, state="readonly", width=27,
             values=["All Algorithms", "K-Means", "GMM", "Bisecting K-Means"]).pack()

row = tk.Frame(left_frame, bg="white"); row.pack(pady=6)
tk.Label(row, text="Clusters (K):", bg="white", font=("Arial", 10, "bold")).pack(side=tk.LEFT)
tk.Spinbox(row, from_=2, to=100, textvariable=k_var, width=6).pack(side=tk.LEFT, padx=5)
tk.Checkbutton(left_frame, text="Plot with PCA (2D)", variable=pca_var,
               bg="white").pack()

run_button = tk.Button(left_frame, text="Run Clustering", command=run_clustering,
                       bg="#27ae60", fg="white", font=("Arial", 11, "bold"), width=26)
run_button.pack(pady=8)

tk.Label(left_frame, text="Scan K Range", font=("Arial", 10, "bold"),
         bg="white").pack(pady=3)
scan_frame = tk.Frame(left_frame, bg="white"); scan_frame.pack()
tk.Label(scan_frame, text="Min K:", bg="white").pack(side=tk.LEFT)
tk.Spinbox(scan_frame, from_=2, to=100, textvariable=min_k_var, width=5).pack(side=tk.LEFT, padx=4)
tk.Label(scan_frame, text="Max K:", bg="white").pack(side=tk.LEFT)
tk.Spinbox(scan_frame, from_=3, to=100, textvariable=max_k_var, width=5).pack(side=tk.LEFT, padx=4)
scan_button = tk.Button(left_frame, text="Scan K Values", command=run_scan,
                        bg="#e67e22", fg="white", width=27)
scan_button.pack(pady=6)

tk.Button(left_frame, text="Export Results CSV", command=export_results,
          bg="#8e44ad", fg="white", width=27).pack(pady=4)
status_label = tk.Label(left_frame, text="", bg="white", fg="#555", wraplength=270)
status_label.pack(pady=4)

# ----- right panel -----
right_frame = tk.Frame(main_frame, bg="white", padx=10, pady=10)
right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

notebook = ttk.Notebook(right_frame)
notebook.pack(fill=tk.BOTH, expand=True)
tab_clusters = tk.Frame(notebook, bg="white")
tab_scan = tk.Frame(notebook, bg="white")
notebook.add(tab_clusters, text="Clustering Visualization")
notebook.add(tab_scan, text="Best K Analysis")

figure = Figure(figsize=(10, 4), dpi=100)
canvas = FigureCanvasTkAgg(figure, master=tab_clusters)
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
scan_figure = Figure(figsize=(10, 4), dpi=100)
scan_canvas = FigureCanvasTkAgg(scan_figure, master=tab_scan)
scan_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

tk.Label(right_frame, text="Evaluation Metrics Comparison", font=("Arial", 14, "bold"),
         bg="white").pack(pady=6)
table_frame = tk.Frame(right_frame, bg="white")
table_frame.pack(fill=tk.X)
metrics_tree = ttk.Treeview(table_frame, columns=METRIC_COLUMNS, show="headings", height=4)
for column in METRIC_COLUMNS:
    metrics_tree.heading(column, text=column)
    metrics_tree.column(column, width=115, anchor=tk.CENTER)
metrics_tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
table_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=metrics_tree.yview)
table_scroll.pack(side=tk.RIGHT, fill=tk.Y)
metrics_tree.configure(yscrollcommand=table_scroll.set)

details_text = tk.Text(right_frame, height=6, font=("Consolas", 10), wrap=tk.WORD)
details_text.pack(fill=tk.BOTH, expand=True, pady=6)

root.mainloop()