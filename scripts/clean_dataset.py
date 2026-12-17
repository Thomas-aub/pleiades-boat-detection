import logging
from pathlib import Path
import rasterio

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def clean_corrupt_tiles(tiled_dir: Path):
    """Parcourt les répertoires d'images, tente de les ouvrir, et supprime si corrompu."""
    # Liste les répertoires de splits (train, val)
    for split in ["train", "val"]:
        img_dir = tiled_dir / "images" / split
        lbl_dir = tiled_dir / "labels" / split
        
        if not img_dir.exists():
            continue
            
        corrupt_count = 0
        for img_path in img_dir.glob("*.tif"):
            try:
                # Tentative d'ouverture de l'image
                with rasterio.open(img_path) as src:
                    _ = src.read(1)
            except Exception:
                # Si erreur, suppression de l'image et du label
                label_path = lbl_dir / f"{img_path.stem}.txt"
                
                logger.info(f"Suppression de l'image corrompue : {img_path.name}")
                img_path.unlink(missing_ok=True)
                label_path.unlink(missing_ok=True)
                corrupt_count += 1
        
        logger.info(f"Split '{split}': {corrupt_count} fichier(s) corrompu(s) supprimé(s).")

if __name__ == "__main__":
    # Ajustez le chemin vers votre dossier 'tiled'
    tiled_path = Path("data/dataset/tiled")
    clean_corrupt_tiles(tiled_path)