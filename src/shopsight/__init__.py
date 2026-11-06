"""ShopSight AI - analyse offline d'engagement client par zone.

Le paquet est volontairement sans dependance a Streamlit ni a Ultralytics a
l'import : seuls ``config``, ``zones``, ``spatial``, ``heatmap`` et ``fusion``
sont importes par les tests unitaires.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
