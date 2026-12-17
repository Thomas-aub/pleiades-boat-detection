import os
import glob
import rasterio
from rasterio.warp import transform_bounds
from shapely.geometry import box
import geopandas as gpd

# --- Paramètres à modifier ---
dossier_images = r"/home/thomas/Documents/code/pleiades-boat-detection/data/pansharpened"
fichier_sortie = r"/home/thomas/Documents/code/pleiades-boat-detection/data/inference/emprises_pleiades.geojson"
# -----------------------------

# Recherche de tous les fichiers .tif et .TIF (même dans des sous-dossiers)
fichiers_tif = glob.glob(os.path.join(dossier_images, "**", "*.tif"), recursive=True)
fichiers_tif += glob.glob(os.path.join(dossier_images, "**", "*.TIF"), recursive=True)

print(f"Trouvé {len(fichiers_tif)} fichiers TIFF. Début de l'extraction...")

donnees = []
erreurs = []

for i, chemin_fichier in enumerate(fichiers_tif):
    try:
        # rasterio n'ouvre que l'en-tête du fichier (très rapide)
        with rasterio.open(chemin_fichier) as src:
            emprise = src.bounds
            crs_origine = src.crs

            # Le standard GeoJSON exige des coordonnées géographiques WGS84 (EPSG:4326)
            # Puisque vos images couvrent Madagascar, elles sont probablement dans différents fuseaux UTM.
            # Ce bloc convertit automatiquement les coordonnées vers le bon format.
            if crs_origine and crs_origine.to_string() != 'EPSG:4326':
                gauche, bas, droite, haut = transform_bounds(crs_origine, 'EPSG:4326', *emprise)
            else:
                gauche, bas, droite, haut = emprise.left, emprise.bottom, emprise.right, emprise.top

            # Création du polygone (rectangle) de l'emprise
            geometrie = box(gauche, bas, droite, haut)

            # On stocke le nom et le chemin pour pouvoir identifier l'image dans QGIS
            donnees.append({
                "nom_fichier": os.path.basename(chemin_fichier),
                "chemin_complet": chemin_fichier,
                "geometry": geometrie
            })

    except Exception as e:
        erreurs.append((chemin_fichier, str(e)))

    # Affichage de la progression
    if (i + 1) % 100 == 0:
        print(f"[{i + 1}/{len(fichiers_tif)}] images traitées...")

# Création du GeoDataFrame et sauvegarde
if donnees:
    # On précise que notre géométrie finale est en WGS84
    gdf = gpd.GeoDataFrame(donnees, crs="EPSG:4326")
    gdf.to_file(fichier_sortie, driver="GeoJSON")
    print(f"\nTerminé ! Fichier GeoJSON sauvegardé ici : {fichier_sortie}")
else:
    print("\nAucune donnée n'a pu être extraite.")

# Rapport d'erreurs (utile si des fichiers TIFF sont corrompus)
if erreurs:
    print(f"\nAttention, {len(erreurs)} fichiers n'ont pas pu être lus :")
    for err in erreurs[:5]:
        print(f" - {err[0]} : {err[1]}")
    if len(erreurs) > 5:
        print("...")