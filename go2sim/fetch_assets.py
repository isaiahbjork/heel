"""Download the sim's assets from Poly Haven (CC0: free to use and redistribute) into go2sim/assets/ (not in git).

    .venv-cam/bin/python go2sim/fetch_assets.py

Textures: diffuse + normal (GL) + roughness JPGs at 1k. Models: glTF at 1k with their textures. Sky: an HDRI at 1k.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

A = Path(__file__).resolve().parent / "assets"
API = "https://api.polyhaven.com"
RES = "1k"
TEXTURES = {  # role -> Poly Haven id
    "gravel": "gravel", "pebbles": "dry_river_pebbles", "stucco": "white_stucco", "block": "concrete_block_wall_02",
    "planks": "brown_planks_05", "rust": "rusty_metal_02", "paving": "precast_stone_paving",
}
MODELS = ["flathead_screwdriver", "cross_pein_hammer", "barrel_03", "metal_trash_can", "fern_02", "fir_sapling",
          "compost_bags", "garden_hose_wall_mounted_01", "crystalline_iceplant",
          "bark_debris_01", "dry_branches_medium_01"]
HDRIS = ["kloofendal_48d_partly_cloudy_puresky", "kloofendal_48d_partly_cloudy", "aarfontein_pan"]
UA = {"User-Agent": "go2sim-asset-fetch"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def save(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(get(url))


def main() -> None:
    A.mkdir(exist_ok=True)
    for role, pid in TEXTURES.items():
        f = json.loads(get(f"{API}/files/{pid}"))
        for key, name in (("Diffuse", "diff"), ("nor_gl", "nor"), ("Rough", "rough")):
            try:
                save(f[key][RES]["jpg"]["url"], A / "tex" / role / f"{name}.jpg")
            except KeyError:
                print(f"  {pid}: no {key}", file=sys.stderr)
        print("texture", role, pid)
    for pid in MODELS:
        f = json.loads(get(f"{API}/files/{pid}"))
        g = f["gltf"][RES]["gltf"]
        d = A / "models" / pid
        save(g["url"], d / f"{pid}.gltf")
        for rel, inc in (g.get("include") or {}).items():
            save(inc["url"], d / rel)
        print("model", pid)
    for pid in HDRIS:
        try:
            f = json.loads(get(f"{API}/files/{pid}"))
            save(f["hdri"][RES]["hdr"]["url"], A / "sky.hdr")
            print("hdri", pid)
            break
        except Exception as e:
            print(f"  hdri {pid}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
