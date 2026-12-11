# -*- coding: utf-8 -*-
"""
VisionIndus 🌸 : interface Streamlit du projet
« Détection de mouvements et de défauts industriels par opérations sur les images »

Lancement :  streamlit run app.py
Prérequis :  detection_mouvement_defauts.py dans le même dossier.
"""
import os
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import detection_mouvement_defauts as dmd

AUTEURS = "Bel & Kaka"          # <- modifie ici les noms affichés
COURS = "EMI · Modélisation et Informatique Scientifique"

st.set_page_config(page_title="VisionIndus · Mouvement & Défauts", page_icon="🌸",
                   layout="wide", initial_sidebar_state="expanded")

# =============================================================================
# STYLE ROSE
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Poppins', sans-serif !important; }
.block-container { padding-top: 1.6rem; max-width: 1280px; }
h1, h2, h3 { color: #8E1B4E; letter-spacing: -0.3px; }

/* Barre latérale */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #FFD6E8 0%, #FFB3D1 100%); border-right: 0; }
section[data-testid="stSidebar"] * { color: #5A1236 !important; }
.brand { font-size: 1.55rem; font-weight: 700; color: #8E1B4E; margin-bottom: 0; }
.brand-sub { font-size: .78rem; opacity: .8; margin-top: -4px; margin-bottom: 14px; }

/* Bannière */
.hero { background: linear-gradient(120deg, #FF8FB8 0%, #E0457B 55%, #B5266B 100%);
        border-radius: 26px; padding: 38px 42px; color: white; margin-bottom: 22px;
        box-shadow: 0 14px 34px rgba(224, 69, 123, .30); position: relative; overflow: hidden; }
.hero:after { content: "🌸"; position: absolute; right: 34px; top: 10px; font-size: 7rem; opacity: .18; }
.hero h1 { color: white; margin: 0 0 6px 0; font-size: 2.3rem; }
.hero p { margin: 0; font-size: 1.05rem; opacity: .95; }
.badge { display: inline-block; background: rgba(255,255,255,.22); border-radius: 999px;
         padding: 4px 14px; font-size: .78rem; margin: 14px 8px 0 0; backdrop-filter: blur(4px); }

/* Cartes */
.card { background: white; border-radius: 20px; padding: 22px 24px; border: 1px solid #FFD0E3;
        box-shadow: 0 6px 22px rgba(224, 69, 123, .10); height: 100%; }
.card h4 { margin: 0 0 8px 0; color: #B5266B; }
.card p, .card li { color: #5A2A44; font-size: .93rem; }
.kpi { background: linear-gradient(145deg, #FFFFFF 0%, #FFEAF3 100%); border: 1px solid #FFC4DC;
       border-radius: 18px; padding: 16px 18px; text-align: center; box-shadow: 0 4px 16px rgba(224,69,123,.10); }
.kpi-l { font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; color: #B5266B; font-weight: 600; }
.kpi-v { font-size: 1.85rem; font-weight: 700; color: #8E1B4E; line-height: 1.25; }
.kpi-s { font-size: .74rem; color: #9A5776; }

/* Verdict */
.verdict-ok  { background: linear-gradient(120deg,#C9F7DD,#8EE6B5); color:#0B5A32; }
.verdict-nok { background: linear-gradient(120deg,#FFC2D6,#FF7AA8); color:#7A0F3A; }
.verdict { border-radius: 20px; padding: 18px 26px; font-size: 1.35rem; font-weight: 700;
           text-align: center; box-shadow: 0 8px 22px rgba(0,0,0,.08); }

/* Flux du pipeline */
.flow { display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin: 8px 0 4px 0; }
.step { background:white; border:1px solid #FFC4DC; border-radius:14px; padding:9px 15px;
        font-size:.85rem; font-weight:500; color:#8E1B4E; box-shadow:0 3px 10px rgba(224,69,123,.10); }
.arrow { color:#E0457B; font-weight:700; }

/* Widgets */
.stButton > button { background: linear-gradient(120deg, #FF7AA8, #E0457B); color: white; border: 0;
        border-radius: 14px; padding: .55rem 1.3rem; font-weight: 600; box-shadow: 0 6px 16px rgba(224,69,123,.30); }
.stButton > button:hover { transform: translateY(-1px); color: white; box-shadow: 0 9px 20px rgba(224,69,123,.38); }
.stDownloadButton > button { background: white; color: #B5266B; border: 1.5px solid #E0457B; border-radius: 14px; font-weight: 600; }
div[data-testid="stImage"] img { border-radius: 14px; box-shadow: 0 4px 14px rgba(0,0,0,.10); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background: #FFE3EE; border-radius: 12px 12px 0 0; padding: 8px 18px; color: #8E1B4E; }
.stTabs [aria-selected="true"] { background: #E0457B !important; color: white !important; }
.footer { text-align:center; color:#B5266B; font-size:.8rem; margin-top: 34px; opacity:.85; }
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# OUTILS D'AFFICHAGE
# =============================================================================
def kpi(label, value, sub=""):
    st.markdown(f'<div class="kpi"><div class="kpi-l">{label}</div>'
                f'<div class="kpi-v">{value}</div><div class="kpi-s">{sub}</div></div>',
                unsafe_allow_html=True)


def card(title, body):
    st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def flow(steps):
    html = '<span class="arrow">➜</span>'.join(f'<span class="step">{s}</span>' for s in steps)
    st.markdown(f'<div class="flow">{html}</div>', unsafe_allow_html=True)


def show(img, caption=None):
    """Affiche une image OpenCV (BGR ou gris) dans Streamlit (RGB)."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    st.image(img, caption=caption, width="stretch")


def heat(d):
    """Carte de chaleur rose/magma d'une image de différence."""
    d8 = np.clip(d / max(float(d.max()), 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(d8, cv2.COLORMAP_MAGMA)


# =============================================================================
# DONNÉES (avec cache)
# =============================================================================
@st.cache_data(show_spinner=False)
def synth_video(noise: float, n: int):
    return dmd.make_synthetic_video(n=n, noise=noise, seed=0)


@st.cache_data(show_spinner=False)
def synth_part(seed: int, noise: float, with_defects: bool):
    return dmd.make_synthetic_part(seed=seed, noise=noise, with_defects=with_defects)


def read_video(data: bytes, suffix: str, max_frames: int, width: int):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        path = tmp.name
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] > width:
            s = width / f.shape[1]
            f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    os.unlink(path)
    return frames


def decode_image(file):
    arr = np.frombuffer(file.getvalue(), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# =============================================================================
# BARRE LATÉRALE
# =============================================================================
PAGES = ["🏠  Accueil", "🎬  Détection de mouvement", "🔍  Détection de défauts",
         "📊  Évaluation & robustesse", "ℹ️  À propos"]
with st.sidebar:
    st.markdown('<p class="brand">🌸 VisionIndus</p>'
                '<p class="brand-sub">Vision par ordinateur pour l\'industrie</p>', unsafe_allow_html=True)
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.caption(f"Projet : **{AUTEURS}**")
    st.caption(COURS)


# =============================================================================
# PAGE : ACCUEIL
# =============================================================================
def page_home():
    st.markdown(f"""
    <div class="hero">
      <h1>Détection de mouvements & de défauts industriels</h1>
      <p>Une chaîne complète de traitement d'images, sans boîte noire : on voit chaque opération,
         on mesure chaque résultat.</p>
      <span class="badge">OpenCV</span><span class="badge">Traitement d'images classique</span>
      <span class="badge">Temps réel</span><span class="badge">Évaluation chiffrée</span>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Méthodes de mouvement", "5", "diff · fond · MOG2 · KNN · flux")
    with c2: kpi("Techniques de défauts", "4", "référence · médian · Canny · Hough")
    with c3: kpi("Métriques", "F1 · IoU", "pixel et objet")
    with c4: kpi("Vitesse", "> 100 FPS", "sur images 320×240")

    st.markdown("### Comment ça marche ?")
    c1, c2 = st.columns(2)
    with c1:
        card("🎬 Module A : Mouvement",
             "<p>Comme un <b>jeu des 7 erreurs</b> entre images successives, ou un fond mémorisé "
             "dont on repère les intrus.</p>")
        flow(["Image", "Gris + flou", "Détecteur", "Morphologie", "Boîtes + suivi"])
    with c2:
        card("🔍 Module B : Défauts",
             "<p>On compare la pièce à une <b>pièce saine</b>, on corrige la lumière, puis on "
             "garde seulement ce qui dépasse le bruit.</p>")
        flow(["Pièce", "Différence", "Correction lumière", "Seuil robuste", "Verdict OK/NOK"])

    st.markdown("### Démarrer")
    st.info("Utilise le menu à gauche. Chaque page propose des **données de démonstration** "
            "(aucun fichier à fournir) et accepte aussi **tes propres vidéos et images**.")


# =============================================================================
# PAGE : MOUVEMENT
# =============================================================================
def page_motion():
    st.markdown("## 🎬 Détection de mouvement")
    st.caption("Compare les méthodes sur une vidéo de convoyeur, synthétique ou importée.")

    left, right = st.columns([1, 2.4], gap="large")
    with left:
        src = st.radio("Source", ["Démo (convoyeur synthétique)", "Importer une vidéo"])
        method = st.selectbox("Méthode", list(dmd.MOTION_LABELS), index=2,
                              format_func=lambda k: dmd.MOTION_LABELS[k])
        min_area = st.slider("Surface minimale d'un objet (px²)", 50, 2000, 300, 50)
        close_k = st.slider("Fermeture morphologique (px)", 1, 21, 9, 2)
        warm = st.slider("Images d'apprentissage ignorées", 0, 30, 12)
        frames = gts = None
        if src.startswith("Démo"):
            noise = st.slider("Bruit ajouté", 0.0, 25.0, 4.0, 1.0)
            frames, gts = synth_video(noise, 120)
        else:
            up = st.file_uploader("Vidéo", type=["mp4", "avi", "mov", "mkv"])
            max_frames = st.slider("Nombre max d'images", 30, 400, 150, 10)
            if up is not None:
                with st.spinner("Lecture de la vidéo..."):
                    frames = read_video(up.getvalue(), os.path.splitext(up.name)[1], max_frames, 480)
                if not frames:
                    st.error("Impossible de lire cette vidéo.")
        go = st.button("🚀 Lancer l'analyse", width="stretch", disabled=frames is None)

    if go and frames:
        det = dmd.make_detectors()[method]
        tracker = dmd.CentroidTracker()
        masks, ann = [], []
        bar = st.progress(0.0, text="Analyse en cours...")
        t0 = time.perf_counter()
        for i, f in enumerate(frames):
            m = dmd.clean_mask(det.apply(f), 3, close_k, max(min_area // 2, 1))
            if i < warm:
                m[:] = 0
            boxes = dmd.find_boxes(m, min_area)
            tracker.update(boxes)
            ann.append(dmd.annotate_motion(f, m, boxes, tracker))
            masks.append(m)
            if i % 10 == 0:
                bar.progress((i + 1) / len(frames), text=f"Analyse en cours... {i + 1}/{len(frames)}")
        bar.empty()
        fps = len(frames) / (time.perf_counter() - t0)
        st.session_state["motion"] = dict(frames=frames, masks=masks, ann=ann, gts=gts, fps=fps,
                                          count=tracker.total_count, method=method, warm=warm)

    res = st.session_state.get("motion")
    with right:
        if not res:
            st.markdown('<div class="card"><h4>Prêt à analyser</h4><p>Choisis une méthode puis clique sur '
                        '<b>Lancer l\'analyse</b>.</p></div>', unsafe_allow_html=True)
            return
        n = len(res["frames"])
        cols = st.columns(4)
        with cols[0]: kpi("Images", n, dmd.MOTION_LABELS[res["method"]])
        with cols[1]: kpi("Vitesse", f"{res['fps']:.0f} FPS", "traitement")
        with cols[2]: kpi("Objets distincts", res["count"], "suivis par identifiant")
        if res["gts"] is not None:
            sc = dmd.pixel_scores(res["masks"][res["warm"] + 3:], res["gts"][res["warm"] + 3:])
            with cols[3]: kpi("F1 pixel", f"{sc['f1']:.2f}", f"IoU {sc['iou']:.2f}")
        else:
            with cols[3]: kpi("Vérité terrain", "—", "vidéo importée")

        idx = st.slider("Image affichée", 0, n - 1, min(n - 1, max(res["warm"] + 20, 0)))
        a, b, c = st.columns(3)
        with a: show(res["frames"][idx], "Image brute")
        with b: show(res["masks"][idx], "Masque de mouvement")
        with c: show(res["ann"][idx], "Résultat annoté + trajectoires")

        t1, t2 = st.tabs(["📈 Activité", "💾 Export"])
        with t1:
            act = pd.DataFrame({"% de pixels en mouvement": [100 * float((m > 0).mean()) for m in res["masks"]]})
            st.area_chart(act, color="#E0457B", height=220)
        with t2:
            if st.button("Préparer la vidéo annotée"):
                path = os.path.join(tempfile.gettempdir(), "mouvement_annote.mp4")
                if dmd.write_video(res["ann"], path, fps=20):
                    with open(path, "rb") as fh:
                        st.download_button("⬇️ Télécharger la vidéo (.mp4)", fh.read(),
                                           "mouvement_annote.mp4", "video/mp4")
                else:
                    st.error("Encodage vidéo indisponible sur cette machine.")


# =============================================================================
# PAGE : DÉFAUTS
# =============================================================================
def page_defects():
    st.markdown("## 🔍 Détection de défauts")
    st.caption("Contrôle qualité de surface : compare une pièce à une pièce saine, ou détecte sans référence.")

    left, right = st.columns([1, 2.6], gap="large")
    test = ref = gt = None
    with left:
        src = st.radio("Source", ["Démo (pièce synthétique)", "Importer des images"])
        if src.startswith("Démo"):
            seed = st.slider("Pièce n°", 0, 40, 3)
            noise = st.slider("Bruit capteur", 1.0, 15.0, 3.0, 0.5)
            wd = st.checkbox("Pièce défectueuse", value=True)
            ref, test, gt = synth_part(seed, noise, wd)
        else:
            f_test = st.file_uploader("Image de la pièce à contrôler", type=["png", "jpg", "jpeg", "bmp", "tif"])
            f_ref = st.file_uploader("Image de référence (optionnel)", type=["png", "jpg", "jpeg", "bmp", "tif"])
            if f_test is not None:
                test = decode_image(f_test)
            if f_ref is not None and test is not None:
                ref = decode_image(f_ref)
                if ref is not None and ref.shape[:2] != test.shape[:2]:
                    ref = cv2.resize(ref, (test.shape[1], test.shape[0]))

        st.markdown("**Paramètres**")
        mode = st.radio("Méthode", ["Avec référence", "Sans référence"],
                        index=0 if ref is not None else 1, horizontal=True)
        k = st.slider("Sensibilité k (petit = plus sensible)", 2.0, 10.0, 5.0, 0.5)
        blur = st.select_slider("Flou gaussien", options=[0, 3, 5, 7, 9], value=3)
        close_k = st.slider("Fermeture morphologique", 1, 11, 3, 2)
        min_area = st.slider("Aire minimale d'un défaut (px²)", 1, 200, 15)
        adv = st.expander("Options avancées")
        with adv:
            clahe = st.checkbox("Égalisation CLAHE", False)
            illum = st.checkbox("Correction d'éclairage", True)
            otsu = st.checkbox("Seuil d'Otsu (au lieu du seuil robuste)", False)
            bg_k = st.slider("Taille du fond local (sans réf.)", 11, 101, 41, 10)

    with right:
        if test is None:
            st.markdown('<div class="card"><h4>En attente d\'une image</h4>'
                        '<p>Importe une pièce à contrôler, ou passe en mode démo.</p></div>', unsafe_allow_html=True)
            return

        if mode.startswith("Avec") and ref is not None:
            mask, steps = dmd.detect_with_reference(
                test, ref, blur=blur, clahe=clahe, illum_correction=illum,
                thr_mode="otsu" if otsu else "mad", k=k, open_k=0, close_k=close_k,
                min_area=min_area, return_steps=True)
        else:
            if mode.startswith("Avec"):
                st.warning("Aucune référence fournie : passage en mode « sans référence ».")
            mask, steps = dmd.detect_without_reference(
                test, blur=max(blur, 1), bg_ksize=bg_k, k=k, open_k=0, close_k=close_k,
                min_area=min_area, return_steps=True)

        feats = dmd.characterize(mask, test, min_area=min_area)
        ann = dmd.annotate_defects(test, mask, feats)

        v1, v2 = st.columns([1.3, 2])
        with v1:
            ok = len(feats) == 0
            st.markdown(f'<div class="verdict {"verdict-ok" if ok else "verdict-nok"}">'
                        f'{"✅ Pièce conforme" if ok else "⚠️ Pièce non conforme"}<br>'
                        f'<span style="font-size:.9rem;font-weight:500">{len(feats)} défaut(s) détecté(s)</span></div>',
                        unsafe_allow_html=True)
        with v2:
            c = st.columns(3)
            with c[0]: kpi("Seuil", f"{steps['thr']:.1f}", "niveaux de gris")
            with c[1]: kpi("Surface défectueuse", f"{int((mask > 0).sum())}", "pixels")
            if gt is not None:
                sc = dmd.pixel_scores([mask], [gt])
                hg, tg, hp, tp = dmd.object_counts(mask, gt)
                with c[2]: kpi("Défauts trouvés", f"{hg}/{tg}", f"F1 pixel {sc['f1']:.2f}")
            else:
                with c[2]: kpi("Vérité terrain", "—", "images importées")

        st.markdown("#### Pipeline étape par étape")
        cols = st.columns(4)
        with cols[0]: show(ref if ref is not None else test, "1. Référence" if ref is not None else "1. Pièce")
        with cols[1]: show(test, "2. Pièce testée")
        with cols[2]: show(heat(steps["diff"]), "3. Écart (corrigé)")
        with cols[3]: show(ann, "4. Résultat annoté")

        t1, t2, t3 = st.tabs(["📋 Défauts détectés", "📐 Lignes (Hough)", "💾 Export"])
        with t1:
            if feats:
                df = pd.DataFrame([{"Type": f["label"], "Aire (px²)": round(f["area"]),
                                    "Circularité": round(f["circularity"], 2),
                                    "Allongement": round(f["aspect"], 1),
                                    "Contraste": round(f["contrast"], 1),
                                    "Position (x,y)": f"{f['bbox'][0]}, {f['bbox'][1]}"} for f in feats])
                st.dataframe(df, width="stretch", hide_index=True)
                st.caption("Règles : allongement ≥ 3,5 → rayure/fissure ; circularité ≥ 0,55 → tache/impact ; sinon irrégulier.")
            else:
                st.success("Aucun défaut au-dessus du seuil de sensibilité.")
        with t2:
            edges, lines = dmd.detect_lines_hough(test)
            hough = cv2.cvtColor(to_gray_u8(test), cv2.COLOR_GRAY2BGR)
            for (x1, y1, x2, y2) in lines:
                cv2.line(hough, (x1, y1), (x2, y2), (180, 40, 230), 2)
            a, b = st.columns(2)
            with a: show(edges, "Contours (Canny)")
            with b: show(hough, f"{len(lines)} segment(s) détecté(s) (Hough)")
        with t3:
            ok_, buf = cv2.imencode(".png", ann)
            if ok_:
                st.download_button("⬇️ Télécharger l'image annotée", buf.tobytes(), "defauts_resultat.png", "image/png")


def to_gray_u8(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# =============================================================================
# PAGE : ÉVALUATION
# =============================================================================
@st.cache_data(show_spinner=False)
def run_eval(which: str):
    out = tempfile.mkdtemp(prefix="eval_")
    if which == "motion":
        rows = dmd.evaluate_motion(out)
        dmd.evaluate_motion_robustness(out)
        heads = ["Méthode", "Précision", "Rappel", "F1", "IoU", "FPS"]
        figs = ["fig_motion_comparison.png", "fig_motion_robustness.png"]
    else:
        rows = dmd.evaluate_defects(out)
        dmd.evaluate_defects_robustness(out)
        heads = ["Configuration", "Rappel objet", "Précision objet", "F1 pixel", "IoU pixel",
                 "Détection image", "Fausses alarmes"]
        figs = ["fig_defects_ablation.png", "fig_defects_robustness.png"]
    df = pd.DataFrame(rows, columns=heads)
    imgs = []
    for f in figs:
        with open(os.path.join(out, f), "rb") as fh:
            imgs.append(fh.read())
    return df, imgs


def page_eval():
    st.markdown("## 📊 Évaluation & robustesse")
    st.caption("Benchmarks chiffrés sur données synthétiques avec vérité terrain connue.")
    t1, t2 = st.tabs(["🎬 Mouvement : comparaison", "🔍 Défauts : ablation"])
    for tab, which in ((t1, "motion"), (t2, "defects")):
        with tab:
            if st.button("Lancer le benchmark", key=f"b_{which}"):
                with st.spinner("Calcul en cours (quelques secondes)..."):
                    st.session_state[f"eval_{which}"] = run_eval(which)
            res = st.session_state.get(f"eval_{which}")
            if not res:
                st.info("Clique sur le bouton pour générer les tableaux et les courbes.")
                continue
            df, imgs = res
            num = df.select_dtypes("number").columns
            st.dataframe(df.style.format({c: "{:.2f}" for c in num}).background_gradient(
                cmap="RdPu", subset=[c for c in num if c != "FPS"]), width="stretch", hide_index=True)
            st.download_button("⬇️ Exporter en CSV", df.to_csv(index=False).encode("utf-8"),
                               f"{which}_resultats.csv", "text/csv", key=f"d_{which}")
            a, b = st.columns(2)
            with a: st.image(imgs[0], width="stretch")
            with b: st.image(imgs[1], width="stretch")


# =============================================================================
# PAGE : À PROPOS
# =============================================================================
def page_about():
    st.markdown("## ℹ️ À propos")
    c1, c2 = st.columns(2)
    with c1:
        card("🎯 Objectif",
             "<p>Automatiser la surveillance de mouvement et le contrôle qualité de surface avec des "
             "<b>opérations d'image classiques</b> : interprétables, rapides, sans entraînement.</p>"
             f"<p><b>Équipe :</b> {AUTEURS}<br><b>Cadre :</b> {COURS}</p>")
    with c2:
        card("🧰 Technologies", "<ul><li>Python, OpenCV, NumPy</li><li>Matplotlib, pandas</li>"
                                "<li>Streamlit (interface)</li></ul>")
    st.markdown("### Limites & perspectives")
    st.markdown("- Les benchmarks sont **synthétiques** : à confirmer sur MVTec AD, NEU et de vraies vidéos de ligne.\n"
                "- La différence d'images échoue sur les objets uniformes (seuls les bords changent).\n"
                "- Le flou réduit le bruit mais élargit les rayures fines : compromis à régler selon l'usage.\n"
                "- Perspective : comparer avec un autoencodeur ou un U-Net, et passer en flux temps réel.")


# =============================================================================
ROUTES = {PAGES[0]: page_home, PAGES[1]: page_motion, PAGES[2]: page_defects,
          PAGES[3]: page_eval, PAGES[4]: page_about}
ROUTES[page]()
st.markdown(f'<div class="footer">🌸 VisionIndus · {AUTEURS} · {COURS}</div>', unsafe_allow_html=True)
