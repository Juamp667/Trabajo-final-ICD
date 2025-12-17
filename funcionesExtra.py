from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    make_scorer,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score
)
import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd
import seaborn as sns
from tqdm.auto import tqdm
import plotly.graph_objects as go
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # necesario para proyección 3D
from scipy.stats import multivariate_normal
import matplotlib.patches as mpatches
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import statsmodels.api as sm
from matplotlib.colors import ListedColormap


def gs_to_score_df_reg(estimator, param_grid, X_train, y_train, cv=5):
    """
    Versión para problemas de REGRESIÓN.
    Devuelve un DataFrame con hiperparámetros + métricas de CV y el GridSearchCV ya entrenado.
    """

    # 1. Definir diccionario de scorers (nombres internos de sklearn)
    scoring = {
        "r2": "r2"
    }

    gs = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=scoring,
        refit="r2",          # métrica principal para elegir el mejor modelo
        cv=cv,
        n_jobs=-1,
        return_train_score=True
    )
    gs.fit(X_train, y_train)

    cvres = gs.cv_results_
    cvres_df = pd.DataFrame(cvres)

    # 2. Construir DataFrame con hiperparámetros y métricas

    # Dummy solo para tener una col por cada hiperparámetro (misma estructura que tu versión)
    dummy_df = pd.DataFrame(
        {"dummy_col": ["_" for params in cvres["params"]] for param_name in param_grid.keys()},
    )

    # Hiperparámetros
    hiperparams_df = pd.DataFrame(
        {param_name: [params[param_name] for params in cvres["params"]] for param_name in param_grid.keys()},
    )

    # Medias de cada métrica en test
    means_df = pd.DataFrame(
        {f"mean_test_{score_name}": cvres[f"mean_test_{score_name}"]
         for score_name in scoring.keys()}
    )

    # Desviaciones típicas de cada métrica en test
    stds_df = pd.DataFrame(
        {f"std_test_{score_name}": cvres[f"std_test_{score_name}"]
         for score_name in scoring.keys()}
    )

    # Lista de scores por split de CV para cada métrica
    scores_list_df = pd.DataFrame(
        {
            f"score_list_{score_name}": [
                cvres_df.iloc[row_i, :][
                    [f"split{cv_i}_test_{score_name}" for cv_i in range(cv)]
                ].values
                for row_i in range(len(cvres_df))
            ]
            for score_name in scoring.keys()
        }
    )

    df = pd.concat([dummy_df, hiperparams_df, means_df, stds_df, scores_list_df], axis=1)

    return df, gs


def gs_to_score_df(estimator, param_grid, X_train, y_train, cv=5, pos_label=1):
    # 1. Definir diccionario de scorers
    scoring = {
        "balanced_accuracy": "balanced_accuracy",
        "f1": make_scorer(f1_score, pos_label=pos_label),
        "precision": make_scorer(precision_score, pos_label=pos_label),
        "recall": make_scorer(recall_score, pos_label=pos_label),
    }

    gs = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=scoring,
        refit="balanced_accuracy",   # métrica principal para elegir el mejor modelo
        cv=cv,
        n_jobs=-1,
        return_train_score=True
    )
    gs.fit(X_train, y_train)

    cvres = gs.cv_results_
    cvres_df = pd.DataFrame(cvres)

    

    # 2. Construir DataFrame con hiperparámetros y métricas
    dummy_df = pd.DataFrame(
        {"dummy_col":["_" for params in cvres["params"]] for param_name in param_grid.keys()},
    )

    hiperparams_df = pd.DataFrame(
        {param_name:[params[param_name] for params in cvres["params"]] for param_name in param_grid.keys()},
    )

    means_df = pd.DataFrame(
        {f"mean_test_{score_name}":cvres[f"mean_test_{score_name}"] for score_name in scoring.keys()}
    )

    stds_df = pd.DataFrame(
        {f"std_test_{score_name}":cvres[f"std_test_{score_name}"] for score_name in scoring.keys()}
    )

    scores_list_df = pd.DataFrame(
        {
            f"score_list_{score_name}"
            :
            [cvres_df.iloc[row_i,:][[f"split{cv_i}_test_{score_name}" for cv_i in range(cv)]].values for row_i in range(len(cvres_df))] 
            for score_name in scoring.keys()
        }
    )

    df = pd.concat([dummy_df,hiperparams_df, means_df, stds_df, scores_list_df], axis=1)

    return df, gs




# def plot_scores_multimetric_single_figure(
#     df_scores,
#     x_var,
#     label_var,
#     metrics,
#     tpe = "mean_std_plots",
#     nrow = 2,
#     ncol = 2,
#     fs=None,
#     suptitle=None,
#     x_tick_labels = None,
#     x_tick_lab_bool = False,
#     sharey=False
#     ):
#     n_metrics = len(metrics)
#     colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]

#     labels = df_scores[label_var].unique()

#     fig, axes = plt.subplots(
#         nrow, ncol,
#         figsize=((4 * nrow, 3*ncol) if not fs else fs),
#         sharey=sharey
#     )

#     if tpe == "mean_std_plots":
#         for j, metric in enumerate(metrics): # Una gráfica por métrica
#             row_i = j//nrow
#             col_i = (j+1)//nrow-row_i
#             ax = axes[row_i, col_i]
            
            
#             for label_i, label_name in enumerate(labels):
#                 label_df = df_scores[df_scores[label_var]==label_name]  #Sub_df correspondiente a label=label_name
#                 x = label_df[x_var] # Valores eje x
#                 mean_col = label_df[f"mean_test_{metric}"]  # Medias
#                 std_col  = label_df[f"std_test_{metric}"] # Desv Standar
#                 label_name = labels[label_i] # Nombre label
#                 label_color = colors[label_i] # Color label

#                 # Curva de la media
#                 ax.plot(
#                     x, mean_col,
#                     marker="o",
#                     linewidth=2,
#                     markersize=4,
#                     label=label_name,
#                     color=label_color
#                 )

#                 # Curvas media ± std (sin etiqueta para que no salgan en la leyenda)
#                 ax.plot(
#                     x, mean_col + std_col,
#                     linewidth=1,
#                     color=label_color,
#                     alpha=1
#                 )
#                 ax.plot(
#                     x, mean_col - std_col,
#                     linewidth=1,
#                     color=label_color,
#                     alpha=1
#                 )
#             ax.set_xlabel(x_var)
#             ax.set_ylabel(metric)
#             ax.set_xticks(x)
#             if x_tick_lab_bool:
#                 ax.set_xticks(x, labels = x_tick_labels)
#             else:
#                 ax.set_xticks(x if len(x)<15 else x[::len(x)//10])

#     elif tpe == "boxplot":
#         for j, metric in enumerate(metrics):
#             row_i = j//nrow
#             col_i = (j+1)//nrow-row_i
#             ax = axes[row_i, col_i]
            
#             for label_i, label_name in enumerate(labels):
#                 label_df = df_scores[df_scores[label_var]==label_name]  #Sub_df correspondiente a label=label_name
#                 x = np.array(label_df[x_var]) # Valores eje x
#                 label_scores = label_df[f"score_list_{metric}"]
#                 label_name = labels[label_i]
#                 label_color = colors[label_i]

#                 # Curva de la media
#                 widths = 0.5*(x-np.concatenate([[2*x[0]-x[1] if  x[0]!=1 else 0],x[:-1]]))/len(labels) if len(x)>1 else 0.2
#                 bp = ax.boxplot(
#                     label_scores,
#                     widths = widths,
#                     positions = x-widths*label_i if len(x)>1 else x-0.2*label_i, 
#                     label = label_name,
#                     patch_artist=True,
#                     manage_ticks=False
#                 )

#                 # Colorear cajas según label
#                 for patch in bp["boxes"]:
#                     patch.set_facecolor(label_color)
#                     patch.set_edgecolor("black")

#                 for median in bp["medians"]:
#                     median.set_color("black")
#                     median.set_linewidth(1.5)   # aumenta o reduce grosor a tu gusto

#             ax.set_xlabel(x_var)
#             ax.set_ylabel(metric)
            
#             if x_tick_lab_bool:
#                 ax.set_xticks(x, labels = x_tick_labels)
#             else:
#                 ax.set_xticks(x if len(x)<15 else x[::len(x)//10])

#     plt.tight_layout(rect=[0, 0, 1, 0.92])
#     fig.suptitle(
#         "Puntuaciones según hiperparámetros" if not suptitle else suptitle,
#         fontweight=900
#     )
#     # === LEYENDA GLOBAL ===
#     # Coger handles y labels del primer eje (todos tienen los mismos)
#     handles, labels_legend = axes[0, 0].get_legend_handles_labels()

#     if len(labels)>1:
#         fig.legend(
#             handles, labels_legend,
#             title=label_var,
#             loc="upper center",        # arriba centrado
#             bbox_to_anchor=(0.5, 0.02),  # o (0.5, 0.96) si la quieres arriba
#             ncol=len(labels_legend)    # todas las etiquetas en una fila
#         )
#     plt.show()

def plot_scores_multimetric_single_figure(
    df_scores,
    x_var,
    label_var,
    metrics,
    tpe="mean_std_plots",
    nrow=2,
    ncol=2,
    fs=None,
    suptitle=None,
    x_tick_labels=None,
    x_tick_lab_bool=False,
    sharey=False,
    overlay_trend=False,   # NUEVO: superponer curvas de tendencia en boxplot
    trend_stat="median"      # "mean" o "median"
):
    n_metrics = len(metrics)
    colors = ["tab:blue", "tab:orange", "tab:green",
              "tab:red", "tab:purple", "tab:brown"]

    labels = df_scores[label_var].unique()

    fig, axes = plt.subplots(
        nrow, ncol,
        figsize=((4 * ncol, 3 * nrow) if not fs else fs),
        sharey=sharey
    )

    # --- Asegurar que axes sea SIEMPRE 2D ---
    if nrow == 1 and ncol == 1:
        axes = np.array([[axes]])
    elif nrow == 1:
        axes = axes.reshape(1, -1)      # 1 x ncol
    elif ncol == 1:
        axes = axes.reshape(-1, 1)      # nrow x 1

    # Función auxiliar para obtener (row_i, col_i)
    def get_ax(j):
        row_i = j // ncol
        col_i = j % ncol
        return axes[row_i, col_i]

    # ============================
    #   Caso mean ± std
    # ============================
    if tpe == "mean_std_plots":
        for j, metric in enumerate(metrics):  # Una gráfica por métrica
            ax = get_ax(j)
            
            for label_i, label_name in enumerate(labels):
                label_df = df_scores[df_scores[label_var] == label_name]
                x = label_df[x_var]  # Valores eje x
                mean_col = label_df[f"mean_test_{metric}"]
                std_col  = label_df[f"std_test_{metric}"]
                label_color = colors[label_i % len(colors)]

                # Curva de la media
                ax.plot(
                    x, mean_col,
                    marker="o",
                    linewidth=2,
                    markersize=4,
                    label=label_name,
                    color=label_color
                )

                # Curvas media ± std
                ax.plot(
                    x, mean_col + std_col,
                    linewidth=1,
                    color=label_color,
                    alpha=1
                )
                ax.plot(
                    x, mean_col - std_col,
                    linewidth=1,
                    color=label_color,
                    alpha=1
                )

            ax.set_xlabel(x_var)
            ax.set_ylabel(metric)

            x_vals = np.array(x)

            if x_tick_lab_bool and (x_tick_labels is not None):
                ax.set_xticks(x_vals)
                ax.set_xticklabels(x_tick_labels, rotation=45, ha="right")
            else:
                if len(x_vals) < 15:
                    ax.set_xticks(x_vals)
                else:
                    step = max(1, len(x_vals) // 10)
                    ax.set_xticks(x_vals[::step])

    # ============================
    #   Caso boxplot (+ tendencia)
    # ============================
    elif tpe == "boxplot":
        for j, metric in enumerate(metrics):
            ax = get_ax(j)
            
            for label_i, label_name in enumerate(labels):
                label_df = df_scores[df_scores[label_var] == label_name]
                x = np.array(label_df[x_var])           # Valores eje x
                label_scores = label_df[f"score_list_{metric}"]
                label_color = colors[label_i % len(colors)]

                # Anchura de las cajas
                if len(x) > 1:
                    prev = np.concatenate(
                        [[2 * x[0] - x[1]], x[:-1]]
                    )
                    widths = 0.5 * (x - prev) / len(labels)
                    positions = x - widths * label_i
                else:
                    widths = 0.2
                    positions = x - 0.2 * label_i

                bp = ax.boxplot(
                    label_scores,
                    widths=widths,
                    positions=positions,
                    label=label_name,
                    patch_artist=True,
                    manage_ticks=False
                )

                # Colorear cajas según label
                for patch in bp["boxes"]:
                    patch.set_facecolor(label_color)
                    patch.set_edgecolor("black")

                for median in bp["medians"]:
                    median.set_color("black")
                    median.set_linewidth(1.5)

                # ========= CURVA DE TENDENCIA =========
                if overlay_trend:
                    if trend_stat == "mean":
                        trend_vals = [np.mean(scores) for scores in label_scores]
                    elif trend_stat == "median":
                        trend_vals = [np.median(scores) for scores in label_scores]
                    else:
                        raise ValueError("trend_stat debe ser 'mean' o 'median'.")

                    ax.plot(
                        positions,
                        trend_vals,
                        marker="o",
                        linestyle="dashed",
                        linewidth=2,
                        color=label_color,
                        alpha=0.9
                    )

            ax.set_xlabel(x_var)
            ax.set_ylabel(metric)

            x_vals = np.array(x)

            if x_tick_lab_bool and (x_tick_labels is not None):
                ax.set_xticks(x_vals)
                ax.set_xticklabels(x_tick_labels, rotation=45, ha="right")
            else:
                if len(x_vals) < 15:
                    ax.set_xticks(x_vals)
                else:
                    step = max(1, len(x_vals) // 10)
                    ax.set_xticks(x_vals[::step])

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.suptitle(
        "Puntuaciones según hiperparámetros" if not suptitle else suptitle,
        fontweight=900
    )

    # === LEYENDA GLOBAL ===
    handles, labels_legend = axes[0, 0].get_legend_handles_labels()

    if len(labels_legend) > 0 and len(labels) > 1:
        fig.legend(
            handles, labels_legend,
            title=label_var,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=len(labels_legend)
        )
    plt.show()



from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from sklearn.model_selection import cross_validate

def sfs_cv_to_score_df(
    estimator,
    X_train,
    y_train,
    pred_names,
    cv,
    sfs_scoring,
    cv_scoring
    ):

    # Definir el SFS (lo dejamos con accuracy, considerando que para guiar la selección)
    sfs = SFS(
        estimator=estimator,
        k_features=len(pred_names),
        forward=True,
        scoring=sfs_scoring,
        cv=cv,
        n_jobs=-1
    )

    # Ajustar el SFS para obtener los posiblemente mejores modelos con 1, 2, 3, ... variables
    sfs.fit(X_train, y_train)


    # Guardo resultados
    df_rows = []

    last_feat_idx = []

    for step, info in sfs.subsets_.items():
        feat_idx   = list(info["feature_idx"])  # Vector de índices de los predictores incluidos en el modelo con (step+1) predictores
        feat_names = [pred_names[i] for i in feat_idx]  # Vector de nombres de los predictores incluidos en el modelo  con (step+1) predictores
        
        new_feat_idx = [i for i in feat_idx if i not in last_feat_idx][0]
        new_feat_name = pred_names[new_feat_idx] 

        last_feat_idx = feat_idx
        
        # Cross-validate para ESTE subconjunto de variables
        cvres = cross_validate(
            estimator,
            X_train[:, feat_idx],
            y_train,
            cv=cv,
            scoring=cv_scoring
        )

        cvres = pd.DataFrame(cvres)



        # Construir DataFrame con predictores y métricas
        preds_df = pd.DataFrame(
            {
                "dummy_label":"_",
                "step":step, 
                "pred_name":[feat_names],
                "new_feat_idx":new_feat_idx,
                "new_feat_name":new_feat_name
            },
        )
        
        means_df = pd.DataFrame(
            {f"mean_test_{score_name}":[cvres[f"test_{score_name}"].mean()] for score_name in cv_scoring.keys()}
        )
        
        
        stds_df = pd.DataFrame(
            {f"std_test_{score_name}":[cvres[f"test_{score_name}"].std()] for score_name in cv_scoring.keys()}
        )

        scores_list_df = pd.DataFrame(
            {f"score_list_{score_name}":[np.array(cvres[f"test_{score_name}"])] for score_name in cv_scoring.keys()}
        )

        df_rows.append(pd.concat([preds_df, means_df, stds_df, scores_list_df], axis=1))
        
    sfs_df = pd.concat(df_rows, axis=0)

    return sfs_df



def clf_model_test(
    estimator,
    X_train,
    y_train,
    X_test,
    y_test,
    preds_idx,
    ds
):
    print(f"Predictores a emplear: {ds.columns[preds_idx]}")

    estimator.fit(X_train[:, preds_idx], y_train)

    # Predicciones en test
    y_pred = estimator.predict(X_test[:, preds_idx])

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:\n", cm)
    print()

    # Métricas
    acc  = accuracy_score(y_test, y_pred)
    bacc = balanced_accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)

    print(f"Accuracy:           {acc:.4f}")
    print(f"Balanced accuracy:  {bacc:.4f}")
    print(f"F1 score:           {f1:.4f}")
    print(f"Precision:          {prec:.4f}")
    print(f"Recall (sensibilidad): {rec:.4f}")








def plot_lda_gaussians_regions_3d(lda, X, y, feature_indices=(0, 1),
                                  class_labels=None,
                                  grid_points=80,
                                  elev=30, azim=-60,
                                  feature_names=(0, 1)):
    """
    Dibuja en el Axes3D actual (creado fuera con projection="3d").
    NO crea figura ni hace plt.show().
    """

    X = np.asarray(X)
    y = np.asarray(y)

    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("Esta función está pensada para exactamente 2 clases.")

    i, j = feature_indices
    X_2d = X[:, [i, j]]

    # Medias y covarianza pooled
    means = []
    N_total = X_2d.shape[0]
    K = len(classes)
    pooled_cov = np.zeros((2, 2))

    for c in classes:
        Xc = X_2d[y == c]
        mu_c = Xc.mean(axis=0)
        means.append(mu_c)

        cov_c = np.cov(Xc, rowvar=False, bias=False)
        pooled_cov += (Xc.shape[0] - 1) * cov_c

    pooled_cov /= (N_total - K)
    means = np.vstack(means)

    # Grid
    margin = 0.5
    x_min, x_max = X_2d[:, 0].min() - margin, X_2d[:, 0].max() + margin
    y_min, y_max = X_2d[:, 1].min() - margin, X_2d[:, 1].max() + margin

    xx = np.linspace(x_min, x_max, grid_points)
    yy = np.linspace(y_min, y_max, grid_points)
    XX, YY = np.meshgrid(xx, yy)
    grid = np.column_stack([XX.ravel(), YY.ravel()])

    mvn_0 = multivariate_normal(mean=means[0], cov=pooled_cov)
    mvn_1 = multivariate_normal(mean=means[1], cov=pooled_cov)

    Z0 = mvn_0.pdf(grid).reshape(XX.shape)
    Z1 = mvn_1.pdf(grid).reshape(XX.shape)

    winner_is_0 = Z0 > Z1
    Zmax = np.where(winner_is_0, Z0, Z1)

    if class_labels is None:
        class_labels = [f"Clase {classes[0]}", f"Clase {classes[1]}"]

    color_0 = np.array([0.2, 0.4, 0.8, 0.7])
    color_1 = np.array([0.8, 0.3, 0.3, 0.7])

    facecolors = np.empty(Zmax.shape + (4,), dtype=float)
    facecolors[winner_is_0] = color_0
    facecolors[~winner_is_0] = color_1

    ax = plt.gca()  # aquí asumimos que ya es 3D (projection="3d")

    ax.plot_surface(
        XX, YY, Zmax,
        facecolors=facecolors,
        linewidth=0,
        antialiased=True
    )

    ax.scatter(
        X_2d[y == classes[0], 0],
        X_2d[y == classes[0], 1],
        np.zeros_like(X_2d[y == classes[0], 0]),
        marker="o",
        label=class_labels[0],
        color=color_0
    )

    ax.scatter(
        X_2d[y == classes[1], 0],
        X_2d[y == classes[1], 1],
        np.zeros_like(X_2d[y == classes[1], 0]),
        marker="^",
        label=class_labels[1],
        color=color_1
    )

    ax.set_xlabel(feature_names[0])
    ax.set_ylabel(feature_names[1])
    ax.set_zlabel("Densidad (máxima)")

    ax.view_init(elev=elev, azim=azim)

    patch0 = mpatches.Patch(color=color_0, label=class_labels[0])
    patch1 = mpatches.Patch(color=color_1, label=class_labels[1])
    ax.legend(handles=[patch0, patch1])

    ax.set_title("Regiones de mayor densidad LDA")


def plot_decision_boundary(clf, X, y, feature_names=None, h=0.02):
    """
    Dibuja en los ejes actuales (plt.gca()).
    NO crea figura ni hace plt.show().
    """
    X = np.asarray(X)
    y = np.asarray(y)

    ax = plt.gca()   # usar los ejes actuales

    # 1. Rango de valores para cada eje
    x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h)
    )

    # 2. Predicciones en toda la rejilla
    grid = np.c_[xx.ravel(), yy.ravel()]

    if hasattr(clf, "predict_proba"):
        Z = clf.predict_proba(grid)[:, 1]
        Z = Z.reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.4)
    else:
        Z = clf.predict(grid)
        Z = Z.reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.4)

    # 3. Puntos reales
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k", alpha=0.7)

    # Etiquetas de los ejes
    if feature_names is not None and len(feature_names) == 2:
        ax.set_xlabel(feature_names[0])
        ax.set_ylabel(feature_names[1])
    else:
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")

    ax.set_title("Frontera de decisión")



def plot_1d_decision_boundary(clf, X, y, feature_name=None, h=0.01):
    """
    Dibuja la frontera de decisión de un clasificador sklearn con 1 solo predictor.

    Parámetros
    ----------
    clf : clasificador sklearn ya entrenado (fit hecho)
    X   : array-like, shape (n_muestras,) o (n_muestras, 1)
          Predictor (una sola característica)
    y   : array-like, shape (n_muestras,)
          Etiquetas (se asume binario: 0 y 1)
    feature_name : str, opcional
          Nombre de la variable para el eje X
    h   : float
          Paso de la rejilla para evaluar el modelo
    """

    X = np.asarray(X)
    y = np.asarray(y)

    # Asegurarnos de que X es columna
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("Esta función está pensada para 2 clases (binario).")

    # 1. Rango de valores para la rejilla
    x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    x_grid = np.arange(x_min, x_max, h).reshape(-1, 1)

    # 2. Predicciones en la rejilla
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(x_grid)[:, 1]  # prob clase 1
    else:
        proba = None

    y_pred_grid = clf.predict(x_grid)

    # 3. Encontrar puntos donde cambia la clase predicha (fronteras)
    #    (cambios en la secuencia de predicciones en la rejilla)
    changes = np.where(np.diff(y_pred_grid) != 0)[0]
    decision_points = []
    for idx in changes:
        # frontera aproximada = punto medio entre dos x sucesivos
        x_left = x_grid[idx, 0]
        x_right = x_grid[idx + 1, 0]
        decision_points.append(0.5 * (x_left + x_right))

    # 4. Graficar
    plt.figure(figsize=(8, 4))

    # a) Si tenemos probabilidad, la dibujamos como curva
    if proba is not None:
        plt.plot(x_grid[:, 0], proba, label="P(clase 1)", linewidth=2)
        plt.ylim(-0.05, 1.05)
        plt.ylabel("Probabilidad / etiquetas")
    else:
        plt.ylim(-0.1, 1.1)
        plt.ylabel("Etiqueta")

    # b) Puntos de entrenamiento en la parte inferior/superior según clase
    #    clase 0 en y=0.05, clase 1 en y=0.95
    y_pos = np.where(y == classes[0], 0.05, 0.95)
    plt.scatter(X[:, 0], y_pos, c=y, cmap="bwr", edgecolor="k", label="Datos", alpha=0.8)

    # c) Dibujar las fronteras de decisión (líneas verticales)
    for x_dec in decision_points:
        plt.axvline(x=x_dec, color="k", linestyle="--", alpha=0.8, label="Frontera" if x_dec == decision_points[0] else None)

    # Etiquetas de ejes
    if feature_name is not None:
        plt.xlabel(feature_name)
    else:
        plt.xlabel("X")

    plt.title("Frontera de decisión (1D)")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.show()



def robust_measure(y_real: np.array, y_pred: np.array, measure: str, quant: float=0.9897):
    ''' 
    Función encargada de estimar la medida de calidad `measure` de manera robusta.

    Args:
        y_real: real target value (np.array)
        y_pred: target prediction (np.array)
        measure: escoje entere `r2_score` y `MSE`
        quant: quantil deseado para la medida robusta
    '''

    if measure=="MSE":
        sq_error = (y_real-y_pred)**2
        robust_sq_error = sq_error[sq_error<np.quantile(a=sq_error, q=quant)]
        return np.mean(robust_sq_error)
    
    elif measure=="r2_score":
        y_mean = np.mean(y_real)

        # Calculo ResidualSumofSquares
        rss = (y_real-y_pred)**2
        robust_rss = rss[rss<np.quantile(a=rss, q=quant)]

        # Calculo TotalSumofSquares 
        tss = (y_real-y_mean)**2
        
        return 1 - np.mean(robust_rss)/np.mean(tss)


def slr_fit_and_plot(x, y, feature_name="X", target_name="Y", alpha=0.5):
    """
    Ajusta una regresión lineal simple y grafica el ajuste.

    Parámetros
    ----------
    x : array-like, shape (n_muestras,)
        Predictor (variable explicativa).
    y : array-like, shape (n_muestras,)
        Variable respuesta.
    feature_name : str
        Nombre de la variable X (para etiquetas del gráfico).
    target_name : str
        Nombre de la variable Y (para etiquetas del gráfico).

    Devuelve
    --------
    model : sklearn.linear_model.LinearRegression
        Modelo ajustado.
    r2 : float
        Coeficiente de determinación R^2 en los datos de entrenamiento.
    """
    # Convertir a arrays columna
    x = np.asarray(x).reshape(-1, 1)
    y = np.asarray(y)

    # Ajustar modelo
    model = LinearRegression()
    model.fit(x, y)

    # Predicciones en los propios puntos (para R^2)
    y_pred = model.predict(x)
    r2 = r2_score(y, y_pred)

    # Para dibujar una recta suave hacemos una malla en el rango de x
    x_grid = np.linspace(x.min(), x.max(), 100).reshape(-1, 1)
    y_grid = model.predict(x_grid)

    # --------- Gráfico ---------
    # puntos
    plt.scatter(x, y, alpha=alpha, label="Muestras")
    # recta
    plt.plot(x_grid, y_grid, label="Ajuste", color="red")


    plt.xlabel(feature_name)
    plt.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    plt.ylabel(target_name)
    plt.legend()


def plot_cv_scores_with_table(
    df,
    score_col="cv_scores",
    avg_col="avg_score",
    label_col="new_feature",
    extra_cols=None,
    title="Puntuaciones de validación cruzada",
    xlabel="Modelo / Paso",
    ylabel="$R^2$",
    figsize=(12, 4),
    width_ratios = [1.6, 1]
):
    """
    Dado un DataFrame con resultados de validación cruzada, dibuja:
      - Boxplots de los scores por fila (cv_scores)
      - Línea con la media de score (avg_score)
      - Tabla con resultados a la derecha

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame con al menos las columnas `score_col`, `avg_col`, `label_col`.
        `score_col` debe contener listas/arrays con los scores de cada fold.
    score_col : str
        Nombre de la columna con listas de scores por fold.
    avg_col : str
        Nombre de la columna con la media de los scores.
    label_col : str
        Nombre de la columna para etiquetar el eje X.
    extra_cols : list[str] or None
        Columnas a mostrar en la tabla. Si es None, se usan [label_col, avg_col].
    title, xlabel, ylabel : str
        Títulos y etiquetas de la gráfica.
    figsize : tuple
        Tamaño de la figura (anchura, altura).

    Devuelve
    --------
    fig : matplotlib.figure.Figure
    (ax_plot, ax_table) : tuple
        Ejes de la gráfica y de la tabla.
    """
    if extra_cols is None:
        extra_cols = [label_col, avg_col]

    # Comprobar que las columnas existen
    for col in [score_col, avg_col, label_col] + extra_cols:
        if col not in df.columns:
            raise ValueError(f"La columna '{col}' no está en el DataFrame.")

    # ---------------- Figura y ejes ----------------
    fig, (ax_plot, ax_table) = plt.subplots(
        1, 2,
        figsize=figsize,
        gridspec_kw={"width_ratios": width_ratios}
    )

    # ---------------- Gráfica ----------------
    x = np.arange(len(df))

    # cv_scores como lista de arrays
    box_data = [np.asarray(v) for v in df[score_col]]

    ax_plot.boxplot(box_data, positions=x, widths=0.5)
    ax_plot.plot(
        x,
        df[avg_col],
        marker="o",
        linestyle="dashed",
        label=f"{avg_col}"
    )

    ax_plot.set_xticks(x)
    ax_plot.set_xticklabels(df[label_col], rotation=45, ha="right")
    ax_plot.set_xlabel(xlabel)
    ax_plot.set_ylabel(ylabel)
    ax_plot.set_title(title)
    ax_plot.legend()

    # ---------------- Tabla ----------------
    ax_table.axis("off")

    tabla_df = df[extra_cols].copy()

    # Redondear columnas numéricas
    num_cols = tabla_df.select_dtypes(include=[np.number]).columns
    tabla_df[num_cols] = tabla_df[num_cols].round(3)

    tabla = ax_table.table(
        cellText=tabla_df.values,
        colLabels=tabla_df.columns,
        loc="center",
        cellLoc="center",
        colLoc="center"
    )

    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    tabla.scale(1.2, 1.8)

    # Estilo cabecera + filas "zebra"
    for (row, col), cell in tabla.get_celld().items():
        if row == 0:  # cabecera
            cell.set_facecolor("#e0e0e0")
            cell.set_text_props(weight="bold")
        else:
            if row % 2 == 0:
                cell.set_facecolor("#f9f9f9")
            else:
                cell.set_facecolor("white")

    # Alinear numéricos a la derecha
    for r in range(1, len(tabla_df) + 1):
        for c, name in enumerate(tabla_df.columns):
            if name in num_cols:
                tabla[r, c].get_text().set_ha("right")

    plt.tight_layout()
    plt.show()

    return fig, (ax_plot, ax_table)


import numpy as np
import matplotlib.pyplot as plt

def plot_qda_gaussians_1d_from_model(
    qda,
    X=None,
    y=None,
    grid_points=400,
    ax=None,
    show_decision_boundary=True,
    class_labels=None,
    pred_label="",
    normalize="prior"   # <- "none", "prior", "posterior"
):
    """
    Dibuja curvas 1D del QDA (2 clases, 1 predictor) usando SOLO el modelo.

    normalize:
      - "none": dibuja p(x|Ck) (cada curva integra 1)
      - "prior": dibuja pi_k * p(x|Ck) (densidades ponderadas por priors)
      - "posterior": dibuja P(Ck|x) (posteriores, entre 0 y 1)
    """

    # --- 1) Comprobaciones del modelo ---
    if not hasattr(qda, "classes_"):
        raise ValueError("El modelo QDA no tiene atributo 'classes_'. ¿Está entrenado?")
    classes = qda.classes_
    if len(classes) != 2:
        raise ValueError("Esta función está pensada para exactamente 2 clases.")

    if not hasattr(qda, "means_"):
        raise ValueError("El modelo QDA no tiene atributo 'means_'. ¿Está entrenado?")
    means_ = qda.means_
    if means_.ndim != 2 or means_.shape[1] != 1:
        raise ValueError(f"Requiere 1 predictor. means_.shape = {means_.shape}.")
    means = means_.ravel()

    if not hasattr(qda, "covariance_"):
        raise ValueError(
            "El modelo QDA no tiene 'covariance_'. Entrena con store_covariance=True."
        )
    vars_ = np.array([cov[0, 0] for cov in qda.covariance_])

    if not hasattr(qda, "priors_") or qda.priors_ is None:
        raise ValueError("El modelo QDA no tiene priors (qda.priors_ es None).")
    priors = np.asarray(qda.priors_)
    if priors.shape[0] != len(classes):
        raise ValueError("Dimensión de qda.priors_ incompatible con qda.classes_.")

    # --- 2) Rango en X a partir de medias y varianzas ---
    sigmas = np.sqrt(vars_)
    sigmas_safe = np.where(sigmas == 0, 1e-6, sigmas)

    x_min = np.min(means - 4 * sigmas_safe)
    x_max = np.max(means + 4 * sigmas_safe)
    if np.isclose(x_min, x_max):
        x_min -= 1.0
        x_max += 1.0

    xx = np.linspace(x_min, x_max, int(grid_points))

    # --- 3) Densidades gaussianas p(x|Ck) ---
    def normal_pdf(x, mu, var):
        return (1.0 / np.sqrt(2 * np.pi * var)) * np.exp(-0.5 * (x - mu) ** 2 / var)

    px_ck = np.vstack([normal_pdf(xx, means[k], vars_[k]) for k in range(len(classes))])  # (2, n)

    # --- 4) Normalización solicitada ---
    if normalize == "none":
        curves = px_ck
        y_label = "Densidad  p(x|Ck)"
    elif normalize == "prior":
        curves = priors[:, None] * px_ck
        y_label = "Densidad ponderada  πk·p(x|Ck)"
    elif normalize == "posterior":
        numer = priors[:, None] * px_ck
        denom = np.sum(numer, axis=0, keepdims=True)
        denom = np.where(denom == 0, 1e-12, denom)
        curves = numer / denom
        y_label = "Posterior  P(Ck|x)"
    else:
        raise ValueError("normalize debe ser 'none', 'prior' o 'posterior'.")

    y_max = np.max(curves) if curves.size else 1.0

    # --- 5) Crear ejes ---
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    colors = ["tab:blue", "tab:orange"]

    # --- 6) Puntos (solo para visualizar) ---
    if X is not None and y is not None:
        X = np.asarray(X)
        y = np.asarray(y)

        if X.ndim == 2:
            if X.shape[1] != 1:
                raise ValueError("Si se pasa X, debe tener exactamente 1 columna.")
            x1d = X[:, 0]
        elif X.ndim == 1:
            x1d = X
        else:
            raise ValueError("X debe ser 1D o 2D con 1 columna.")

        # Si estás dibujando posterior, los puntos en y=0 no tienen sentido “en la escala”,
        # pero los dejamos pegados abajo para referencia.
        for idx, cls in enumerate(classes):
            mask = (y == cls)
            ax.scatter(
                x1d[mask],
                np.zeros_like(x1d[mask]) - 0.01 - 0.02 * idx,
                alpha=0.6,
                s=20,
                color=colors[idx],
                label=None
            )

    # --- 7) Etiquetas ---
    if class_labels is None:
        curve_labels = [f"Clase {cls}" for cls in classes]
    elif isinstance(class_labels, dict):
        curve_labels = [class_labels.get(cls, f"Clase {cls}") for cls in classes]
    else:
        curve_labels = list(class_labels)

    # --- 8) Dibujar curvas ---
    for idx, cls in enumerate(classes):
        if normalize == "posterior":
            lab = f"{curve_labels[idx]}"
        elif normalize == "prior":
            lab = f"{curve_labels[idx]} (π={priors[idx]:.2f}, μ={means[idx]:.2f}, σ²={vars_[idx]:.2f})"
        else:
            lab = f"{curve_labels[idx]} (μ={means[idx]:.2f}, σ²={vars_[idx]:.2f})"

        ax.plot(xx, curves[idx], color=colors[idx], lw=2, label=lab)

    # --- 9) Frontera de decisión (posterior=0.5) ---
    if show_decision_boundary:
        proba = qda.predict_proba(xx.reshape(-1, 1))
        diff = proba[:, 0] - proba[:, 1]
        sign_changes = np.where(np.sign(diff[:-1]) * np.sign(diff[1:]) < 0)[0]

        for i, idx_sc in enumerate(sign_changes):
            x0, x1 = xx[idx_sc], xx[idx_sc + 1]
            d0, d1 = diff[idx_sc], diff[idx_sc + 1]
            xb = x0 - d0 * (x1 - x0) / (d1 - d0)

            ax.axvline(
                x=xb, color="k", ls="--", alpha=0.7,
                label="Frontera decisión" if i == 0 else None
            )
            ax.text(
                xb * 0.975,
                y_max * 0.9,
                f"{xb:.2f}",
                rotation=90,
                va="bottom",
                ha="center",
                fontsize=12,
                color="k"
            )

    ax.set_xlabel(pred_label if pred_label else "Predictor")
    ax.set_ylabel(y_label)
    ax.set_title("QDA 1D: curvas por clase")
    ax.legend()
    ax.grid(True, alpha=0.2)

    return ax



def plot_decision_boundary_binary(clf, X, y, feature_names=None, h=0.02):
    X = np.asarray(X)
    y = np.asarray(y)
    ax = plt.gca()

    x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    # Predicción binaria en la rejilla
    if hasattr(clf, "predict"):
        Z = clf.predict(grid)
    else:
        Z = (clf.predict_proba(grid)[:, 1] >= 0.5).astype(int)

    Z = Z.reshape(xx.shape)

    # 0 -> azul, 1 -> rojo (discreto)
    cmap = ListedColormap(["red", "blue"])

    # Fondo (solo dos colores)
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], cmap=cmap, alpha=0.35)

    # Puntos (solo rojo/azul)
    ax.scatter(
        X[:, 0], X[:, 1],
        c=y,
        cmap=cmap,
        vmin=0, vmax=1,     # asegura el mapeo 0->azul, 1->rojo
        edgecolor="k",
        alpha=0.5
    )

    if feature_names is not None and len(feature_names) == 2:
        ax.set_xlabel(feature_names[0])
        ax.set_ylabel(feature_names[1])
    else:
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")

    ax.set_title("Frontera de decisión")




import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
import matplotlib.patches as mpatches

def plot_lda_max_gaussian_region_3d_from_model(
    lda,
    X,
    y,
    feature_indices=(0, 1),
    class_labels=None,
    grid_points=80,
    elev=30,
    azim=-60,
    feature_names=(0, 1)
):
    """
    Dibuja en el Axes3D actual:

      - La distribución (gaussiana) con MAYOR probabilidad POSTERIOR
        en cada punto de la malla: prior_k * pdf_k(x).
      - Los puntos X en z=0 coloreados según la CLASE REAL y.
        **Convención fija**: y==0 -> rojo, y==1 -> azul.

    IMPORTANTE:
    - Usa EXCLUSIVAMENTE la información del modelo LDA de sklearn:
      lda.classes_, lda.means_, lda.covariance_, lda.priors_.
    - Si el modelo no tiene alguno de esos atributos, lanza ValueError.

    No crea figura ni hace plt.show(); asume Axes3D actual.
    """

    # --------- Comprobaciones del modelo ---------
    needed_attrs = ["classes_", "means_", "covariance_", "priors_"]
    for attr in needed_attrs:
        if not hasattr(lda, attr):
            raise ValueError(
                f"El LDA no tiene el atributo '{attr}'. "
                "Entrena el modelo con un solver que almacene la covarianza "
                "(p.ej. solver='lsqr' o 'eigen' con store_covariance=True)."
            )

    classes = lda.classes_
    if len(classes) != 2:
        raise ValueError("Esta función está pensada para exactamente 2 clases.")

    X = np.asarray(X)
    y = np.asarray(y)

    i, j = feature_indices
    X_2d = X[:, [i, j]]

    # --------- Extraer medias, covarianza y priors del modelo ---------
    means_full = lda.means_           # (2, n_features)
    means_2d = means_full[:, [i, j]]  # (2, 2)

    cov_full = lda.covariance_  # pooled, (n_features, n_features)
    cov_2d = cov_full[np.ix_([i, j], [i, j])]  # 2x2

    priors = lda.priors_  # (2,)

    # --------- Construir malla 2D ---------
    margin = 0.5
    x_min, x_max = X_2d[:, 0].min() - margin, X_2d[:, 0].max() + margin
    y_min, y_max = X_2d[:, 1].min() - margin, X_2d[:, 1].max() + margin

    xx = np.linspace(x_min, x_max, grid_points)
    yy = np.linspace(y_min, y_max, grid_points)
    XX, YY = np.meshgrid(xx, yy)
    grid = np.column_stack([XX.ravel(), YY.ravel()])

    # --------- Definir las gaussianas con parámetros del LDA ---------
    mvn_0 = multivariate_normal(mean=means_2d[0], cov=cov_2d)
    mvn_1 = multivariate_normal(mean=means_2d[1], cov=cov_2d)

    pdf0 = mvn_0.pdf(grid).reshape(XX.shape)
    pdf1 = mvn_1.pdf(grid).reshape(XX.shape)

    post0 = priors[0] * pdf0
    post1 = priors[1] * pdf1

    winner_is_0 = post0 > post1
    Zmax = np.where(winner_is_0, post0, post1)

    # --------- Labels ---------
    if class_labels is None:
        class_labels = [f"Clase {classes[0]}", f"Clase {classes[1]}"]

    # --------- Colores para la SUPERFICIE (según orden classes[0]/classes[1]) ---------
    color_0_surface = np.array([0.2, 0.4, 0.8, 0.7])  # azul translúcido
    color_1_surface = np.array([0.8, 0.3, 0.3, 0.7])  # rojo translúcido

    facecolors = np.empty(Zmax.shape + (4,), dtype=float)
    facecolors[winner_is_0] = color_1_surface
    facecolors[~winner_is_0] = color_0_surface

    ax = plt.gca()  # debe ser Axes3D

    # --------- Superficie de probabilidad máxima ---------
    ax.plot_surface(
        XX, YY, Zmax,
        facecolors=facecolors,
        linewidth=0,
        antialiased=True
    )

    # --------- Puntos reales: convención fija y==0 rojo, y==1 azul ---------
    color_y0 = np.array([0.8, 0.3, 0.3, 0.7])  # rojo
    color_y1 = np.array([0.2, 0.4, 0.8, 0.7])  # azul

    ax.scatter(
        X_2d[y == 0, 0],
        X_2d[y == 0, 1],
        np.zeros(np.sum(y == 0)),
        marker="o",
        label="Clase 0",
        color=color_y0
    )

    ax.scatter(
        X_2d[y == 1, 0],
        X_2d[y == 1, 1],
        np.zeros(np.sum(y == 1)),
        marker="^",
        label="Clase 1",
        color=color_y1
    )

    # --------- Etiquetas y vista ---------
    ax.set_xlabel(feature_names[0])
    ax.set_ylabel(feature_names[1])
    ax.set_zlabel("Prob")
    ax.view_init(elev=elev, azim=azim)

    # --------- Leyenda (según convención de las muestras) ---------
    patch0 = mpatches.Patch(color=color_y0, label="Clase 0")
    patch1 = mpatches.Patch(color=color_y1, label="Clase 1")
    ax.legend(handles=[patch0, patch1])

    ax.set_title("Región de máxima probabilidad posterior (LDA)")
