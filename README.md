# Détection de mouvements et de défauts industriels par traitement d'images

## Installation
pip install -r requirements.txt

## Lancer l'interface
streamlit run app.py

## Lancer en ligne de commande
python detection_mouvement_defauts.py demo
python detection_mouvement_defauts.py evaluate
python detection_mouvement_defauts.py motion --video ligne.mp4 --method mog2
python detection_mouvement_defauts.py defects --image test.png --reference ok.png

## Fichiers
- detection_mouvement_defauts.py : code du projet (mouvement + défauts + évaluation)
- app.py : interface Streamlit rose
- .streamlit/config.toml : thème rose
